"""Unit tests for metrics, conformal quantile and the anomaly detector's causality."""
import numpy as np
import pandas as pd
import pytest

from src.config import load_config
from src.ingest import load_dataset
from src.models import AnomalyDetector, conformal_quantile, phm_score, rmse
from src.preprocess import fit_preprocessor, transform


def test_rmse_and_phm():
    assert rmse([10, 20], [10, 20]) == 0
    assert rmse([0, 0], [3, 4]) == pytest.approx(np.sqrt(12.5))
    # late by 10 costs e^1 - 1; early by 13 costs e^1 - 1
    assert phm_score([50], [60]) == pytest.approx(np.e - 1)
    assert phm_score([50], [37]) == pytest.approx(np.e - 1)
    assert phm_score([50], [55]) > phm_score([50], [45])     # late is penalised more


def test_conformal_quantile_coverage_on_exchangeable_data():
    rng = np.random.default_rng(0)
    hits = []
    for _ in range(200):
        cal, new = np.abs(rng.normal(size=200)), np.abs(rng.normal(size=1000))
        hits.append((new <= conformal_quantile(cal, 0.1)).mean())
    assert 0.89 <= np.mean(hits) <= 0.93


@pytest.fixture(scope="module")
def feats():
    cfg = load_config()
    train, _, _ = load_dataset(cfg)
    prep = fit_preprocessor(train, cfg)
    return transform(train[train.unit <= 30], prep), prep


def test_anomaly_detector_is_causal(feats):
    f, prep = feats
    det = AnomalyDetector(prep.signal_cols).fit(f)
    det.threshold_ = 10.0
    full = det.score(f)
    e = f[f.unit == 7].reset_index(drop=True)
    for t in [5, 30, 31, 100, int(e.cycle.max())]:
        part = det.score(e[e.cycle <= t]).iloc[-1]
        ref = full[(f.unit == 7).to_numpy()].reset_index(drop=True).iloc[t - 1]
        assert part.anomaly_score == pytest.approx(ref.anomaly_score)
        assert part.anomaly_persistent == ref.anomaly_persistent


def test_anomaly_scores_rise_towards_failure(feats):
    f, prep = feats
    det = AnomalyDetector(prep.signal_cols).fit(f)
    s = det.smoothed_score(f)
    rul = f.groupby("unit").cycle.transform("max") - f.cycle
    assert s[rul < 20].median() > 3 * s[rul > 150].median()
