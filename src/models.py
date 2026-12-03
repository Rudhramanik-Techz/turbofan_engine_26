"""Models: Mahalanobis anomaly detector, LightGBM RUL regressor, adaptive conformal interval.

The RULBundle is the deployable unit. It holds everything needed to go from feature rows
(output of preprocess.transform) to a prediction with an interval and an anomaly flag.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.covariance import LedoitWolf

from src.preprocess import Preprocessor

LGBM_PARAMS = dict(n_estimators=600, learning_rate=0.03, num_leaves=31, min_child_samples=40,
                   subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=1.0,
                   verbose=-1)
SIGMA_PARAMS = dict(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=100,
                    subsample=0.8, subsample_freq=1, colsample_bytree=0.7, verbose=-1)


# ---------------------------------------------------------------- metrics
def rmse(y_true, y_pred) -> float:
    d = np.asarray(y_pred, float) - np.asarray(y_true, float)
    return float(np.sqrt(np.mean(d ** 2)))


def phm_score(y_true, y_pred) -> float:
    """PHM08 asymmetric score (lower is better). Late predictions (d > 0) cost more."""
    d = np.asarray(y_pred, float) - np.asarray(y_true, float)
    return float(np.sum(np.where(d < 0, np.exp(-d / 13.0) - 1, np.exp(d / 10.0) - 1)))


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """Split-conformal quantile with the finite-sample (n+1) correction."""
    n = len(scores)
    level = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
    return float(np.quantile(scores, level, method="higher"))


# ---------------------------------------------------------------- anomaly detector
def _cumcount(units: pd.Series) -> pd.Series:
    return units.groupby(units.to_numpy(), sort=False).cumcount()


@dataclass
class AnomalyDetector:
    """Per-engine healthy baseline + pooled covariance -> Mahalanobis distance.

    Each engine's baseline is the mean of its own first `baseline_cycles` cycles (expanding
    mean before that, so it stays causal). Covariance is pooled over healthy deviations of
    the training engines. An anomaly is persistent when the smoothed score exceeds the
    threshold in at least k of the last n cycles.
    """
    cols: list[str]
    baseline_cycles: int = 30
    smooth_window: int = 5
    persist_k: int = 3
    persist_n: int = 5
    threshold_quantile: float = 0.99
    precision_: np.ndarray | None = None
    threshold_: float | None = None

    def deviation_frame(self, feats: pd.DataFrame) -> pd.DataFrame:
        """unit, cycle + per-sensor deviation from the engine's healthy baseline (used for drift)."""
        dev, _ = self._deviations(feats)
        out = pd.DataFrame(dev, columns=self.cols, index=feats.index)
        out.insert(0, "cycle", feats["cycle"].to_numpy())
        out.insert(0, "unit", feats["unit"].to_numpy())
        return out

    def _deviations(self, feats: pd.DataFrame) -> tuple[np.ndarray, pd.Series]:
        units = feats["unit"]
        x = feats[self.cols]
        c = _cumcount(units)
        g = x.groupby(units.to_numpy(), sort=False)
        expanding = g.cumsum().div(c + 1, axis=0)
        baseline = expanding.where(c < self.baseline_cycles)
        baseline = baseline.groupby(units.to_numpy(), sort=False).ffill()
        return (x - baseline).to_numpy(float), c

    def fit(self, feats: pd.DataFrame) -> "AnomalyDetector":
        dev, c = self._deviations(feats)
        healthy = dev[(c < self.baseline_cycles).to_numpy()]
        self.precision_ = LedoitWolf().fit(healthy).precision_
        return self

    def raw_score(self, feats: pd.DataFrame) -> pd.Series:
        dev, _ = self._deviations(feats)
        d2 = np.einsum("ij,jk,ik->i", dev, self.precision_, dev)
        return pd.Series(np.sqrt(np.maximum(d2, 0)), index=feats.index)

    def smoothed_score(self, feats: pd.DataFrame) -> pd.Series:
        s = self.raw_score(feats)
        u = feats["unit"].to_numpy()
        return s.groupby(u, sort=False).rolling(self.smooth_window, min_periods=1).mean().droplevel(0).sort_index()

    def set_threshold(self, feats: pd.DataFrame, healthy_mask: np.ndarray) -> float:
        """Threshold = quantile of smoothed scores on known-healthy rows of held-out engines."""
        s = self.smoothed_score(feats).to_numpy()
        self.threshold_ = float(np.quantile(s[healthy_mask], self.threshold_quantile))
        return self.threshold_

    def score(self, feats: pd.DataFrame) -> pd.DataFrame:
        s = self.smoothed_score(feats)
        flag = (s > self.threshold_).astype(int)
        u = feats["unit"].to_numpy()
        hits = flag.groupby(u, sort=False).rolling(self.persist_n, min_periods=1).sum().droplevel(0).sort_index()
        return pd.DataFrame({"anomaly_score": s, "anomaly_flag": flag.astype(bool),
                             "anomaly_persistent": hits >= self.persist_k}, index=feats.index)


# ---------------------------------------------------------------- deployable bundle
@dataclass
class RULBundle:
    prep: Preprocessor
    rul_model: LGBMRegressor
    sigma_model: LGBMRegressor
    anomaly: AnomalyDetector
    q: float                       # conformal quantile of |y - yhat| / sigma
    sigma_floor: float             # lower bound on sigma (avoids zero-width intervals)
    rul_cap: int
    alpha: float
    meta: dict = field(default_factory=dict)
    drift_ref: pd.DataFrame | None = None   # training reference for monitor.py (deviations + cycle)

    def predict_point(self, feats: pd.DataFrame) -> np.ndarray:
        return np.clip(self.rul_model.predict(feats[self.prep.feature_cols]), 0, self.rul_cap)

    def predict_sigma(self, feats: pd.DataFrame, point: np.ndarray) -> np.ndarray:
        x = sigma_inputs(feats, self.prep.feature_cols, point)
        return np.maximum(self.sigma_model.predict(x), self.sigma_floor)

    def predict(self, feats: pd.DataFrame) -> pd.DataFrame:
        """Feature rows -> RUL point, adaptive 1-alpha interval and anomaly state."""
        point = self.predict_point(feats)
        sigma = self.predict_sigma(feats, point)
        half = self.q * sigma
        out = pd.DataFrame({
            "unit": feats["unit"].to_numpy(), "cycle": feats["cycle"].to_numpy(),
            "rul_pred": point, "rul_lo": np.maximum(point - half, 0), "rul_hi": point + half,
        }, index=feats.index)
        out["interval_width"] = out["rul_hi"] - out["rul_lo"]
        out["dq_missing"] = feats["dq_missing"].to_numpy()
        return out.join(self.anomaly.score(feats))

    def save(self, p) -> None:
        joblib.dump(self, p)

    @staticmethod
    def load(p) -> "RULBundle":
        return joblib.load(p)


def sigma_inputs(feats: pd.DataFrame, feature_cols: list[str], point: np.ndarray) -> pd.DataFrame:
    x = feats[feature_cols].copy()
    x["rul_pred"] = point
    return x


def make_rul_model(seed: int) -> LGBMRegressor:
    return LGBMRegressor(random_state=seed, **LGBM_PARAMS)


def make_sigma_model(seed: int) -> LGBMRegressor:
    return LGBMRegressor(random_state=seed, **SIGMA_PARAMS)
