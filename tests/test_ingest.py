"""Ingest must accept the real FD001 files and reject bad ones with a clear message."""
import numpy as np
import pytest

from src.config import load_config
from src.ingest import COLUMNS, DataValidationError, load_dataset, read_cmapss, read_incoming


@pytest.fixture(scope="module")
def data():
    return load_dataset(load_config())


def test_fd001_counts(data):
    train, test, rul = data
    assert train.unit.nunique() == 100
    assert test.unit.nunique() == 100
    assert len(rul) == 100
    assert list(train.columns) == COLUMNS and train.shape[1] == 26


def _write(tmp_path, df, name="bad.txt"):
    p = tmp_path / name
    df.to_csv(p, sep=" ", header=False, index=False, na_rep="NaN")
    return p


def test_rejects_wrong_column_count(tmp_path, data):
    p = _write(tmp_path, data[0].iloc[:50, :25])
    with pytest.raises(DataValidationError, match="expected 26 columns"):
        read_cmapss(p)


def test_rejects_nan(tmp_path, data):
    df = data[0].head(100).copy()
    df.loc[5, "s_2"] = np.nan
    with pytest.raises(DataValidationError, match="missing sensor values"):
        read_cmapss(_write(tmp_path, df))


def test_rejects_non_increasing_cycles(tmp_path, data):
    df = data[0].head(100).copy()
    df.loc[10, "cycle"] = 3
    with pytest.raises(DataValidationError, match="not strictly increasing"):
        read_cmapss(_write(tmp_path, df))


def test_rejects_wrong_unit_count(tmp_path, data):
    df = data[0][data[0].unit <= 5]
    with pytest.raises(DataValidationError, match="expected 100 engines"):
        read_cmapss(_write(tmp_path, df), expected_units=100)


def test_incoming_allows_midlife_and_small_gaps(tmp_path, data):
    df = data[1][data[1].unit == 3].iloc[10:60].copy()   # starts mid-life
    df.iloc[4, df.columns.get_loc("s_7")] = np.nan          # one small gap
    out = read_incoming(_write(tmp_path, df, "incoming.txt"))
    assert len(out) == 50
