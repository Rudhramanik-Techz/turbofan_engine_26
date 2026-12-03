"""Leakage and reproducibility checks for preprocess.py (step 3 gate before any training)."""
import numpy as np
import pandas as pd
import pytest

from src.config import load_config
from src.ingest import load_dataset
from src.preprocess import fit_preprocessor, latest_rows, transform

EXPECTED_DROPPED = {"setting_3", "s_1", "s_5", "s_6", "s_10", "s_16", "s_18", "s_19"}


@pytest.fixture(scope="module")
def setup():
    cfg = load_config()
    train, test, rul = load_dataset(cfg)
    prep = fit_preprocessor(train, cfg)
    return cfg, train, test, prep, transform(train, prep)


def test_variance_rule_drops_flat_columns(setup):
    _, _, _, prep, _ = setup
    assert set(prep.dropped_cols) == EXPECTED_DROPPED
    assert len(prep.signal_cols) == 14


def test_no_nans_in_features(setup):
    _, _, _, prep, feats = setup
    assert not feats[prep.feature_cols].isna().any().any()


@pytest.mark.parametrize("unit", [1, 17, 50, 99])
def test_no_future_rows_used(setup, unit):
    """Features at cycle t must be identical whether or not rows after t exist."""
    _, train, _, prep, full = setup
    engine = train[train.unit == unit]
    full_u = full[full.unit == unit].set_index("cycle", drop=False)
    for t in [1, 2, 5, 10, 29, 30, 31, int(engine.cycle.max()) // 2, int(engine.cycle.max())]:
        trunc = transform(engine[engine.cycle <= t], prep).iloc[-1]
        np.testing.assert_allclose(
            trunc[prep.feature_cols].to_numpy(float),
            full_u.loc[t, prep.feature_cols].to_numpy(float),
            rtol=1e-9, atol=1e-9, err_msg=f"unit {unit} cycle {t}: features depend on future rows")


def test_other_engines_do_not_leak_in(setup):
    """An engine's features must not change when other engines are present."""
    _, train, _, prep, full = setup
    alone = transform(train[train.unit == 42], prep)
    mixed = full[full.unit == 42].reset_index(drop=True)
    pd.testing.assert_frame_equal(alone[prep.feature_cols], mixed[prep.feature_cols])


def test_row_order_does_not_matter(setup):
    _, train, _, prep, full = setup
    shuffled = transform(train.sample(frac=1.0, random_state=0), prep)
    pd.testing.assert_frame_equal(shuffled[prep.feature_cols], full[prep.feature_cols])


def test_forward_fill_stays_within_engine(setup):
    _, train, _, prep, _ = setup
    two = train[train.unit.isin([1, 2])].copy()
    first_row_u2 = two.index[two.unit == 2][0]
    two.loc[first_row_u2, prep.signal_cols] = np.nan     # engine 2 starts with a gap
    feats = transform(two, prep)
    row = feats[(feats.unit == 2) & (feats.cycle == 1)].iloc[0]
    assert row["dq_missing"] == len(prep.signal_cols)
    # no value carried over from engine 1: the gap becomes the training mean (0 after scaling)
    assert np.allclose(row[prep.signal_cols].to_numpy(float), 0.0)


def test_latest_rows_one_per_test_engine(setup):
    _, _, test, prep, _ = setup
    last = latest_rows(transform(test, prep))
    assert len(last) == 100
    assert (last.set_index("unit").cycle == test.groupby("unit").cycle.max()).all()
