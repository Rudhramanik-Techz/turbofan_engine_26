"""Drift statistics and the promote/reject rule."""
import numpy as np
import pytest

from src.config import load_config, path
from src.ingest import read_cmapss
from src.models import RULBundle
from src.monitor import drift_report, psi
from src.registry import bundle_path
from src.retrain import decide

CFG = load_config()


def test_psi_zero_for_same_distribution_and_large_for_shift():
    rng = np.random.default_rng(0)
    ref = rng.normal(size=20_000)
    assert psi(ref, rng.normal(size=20_000)) < 0.01
    assert psi(ref, rng.normal(loc=1.0, size=20_000)) > 0.5


def test_psi_handles_constant_reference():
    assert psi(np.zeros(1000), np.ones(1000)) == 0.0


@pytest.fixture(scope="module")
def bundle():
    return RULBundle.load(bundle_path(CFG))


def test_fd001_test_engines_are_not_drift(bundle):
    """Young (truncated) FD001 engines must not look drifted: the age-stratified comparison handles it."""
    raw = read_cmapss(path(CFG, "raw_dir") / "test_FD001.txt")
    rep = drift_report(bundle, raw, CFG)
    assert rep["stale"] is False and rep["psi_median"] < CFG["monitor"]["psi_stale"]


def test_fd003_is_drift_for_a_model_trained_on_fd001_only(bundle):
    if "FD003" in bundle.meta.get("train_subsets", []):
        pytest.skip("current bundle already trained on FD003")
    raw = read_cmapss(path(CFG, "holdout_dir") / "test_FD003.txt")
    assert drift_report(bundle, raw, CFG)["stale"] is True


def test_too_few_engines_is_not_a_verdict(bundle):
    raw = read_cmapss(path(CFG, "raw_dir") / "test_FD001.txt")
    rep = drift_report(bundle, raw[raw.unit <= 3], CFG)
    assert rep["status"] == "insufficient_data" and rep["stale"] is False


def _m(all_rmse, fd1, fd3, cov=0.9):
    return {"all_rmse": all_rmse, "FD001_rmse": fd1, "FD003_rmse": fd3, "all_coverage": cov}


@pytest.mark.parametrize("chal, prod, promoted, text", [
    (_m(14, 12.5, 15), _m(30, 12.2, 40), True, None),
    (_m(31, 12.0, 40), _m(30, 12.2, 40), False, "overall RMSE not better"),
    (_m(14, 14.0, 14), _m(30, 12.2, 40), False, "FD001 RMSE regressed"),
    (_m(14, 12.5, 15, cov=0.7), _m(30, 12.2, 40), False, "coverage"),
])
def test_promotion_rule(chal, prod, promoted, text):
    ok, reasons = decide(chal, prod, CFG, ["FD001", "FD003"])
    assert ok is promoted
    if text:
        assert any(text in r for r in reasons)
