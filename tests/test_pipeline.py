"""End-to-end pipeline: streaming == batch, bad input rejected, duplicates rejected."""
import numpy as np
import pandas as pd
import pytest

from src.config import load_config
from src.ingest import read_cmapss
from src.models import RULBundle
from src.pipeline import Pipeline
from src.preprocess import transform
from src.registry import bundle_path
from src.reliability import assess
from src.store import Store

CFG = load_config()
UNITS = [3, 20, 42]


@pytest.fixture(scope="module")
def bundle():
    return RULBundle.load(bundle_path(CFG))


@pytest.fixture(scope="module")
def test_rows():
    from src.config import path
    df = read_cmapss(path(CFG, "raw_dir") / "test_FD001.txt")
    return df[df.unit.isin(UNITS)]


@pytest.fixture
def pipe(tmp_path, bundle):
    return Pipeline(CFG, store=Store(tmp_path / "p.db"), bundle=bundle, model_version="test")


def test_streaming_equals_batch(pipe, bundle, test_rows):
    """Replaying one cycle at a time must give exactly the batch predictions."""
    for c in range(1, int(test_rows.cycle.max()) + 1):
        res = pipe.run(test_rows[test_rows.cycle == c], source_name=f"c{c}")
        assert res.rejected is None
    streamed = pipe.store.conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
    assert streamed == len(test_rows)
    live = pd.read_sql("SELECT * FROM predictions ORDER BY unit, cycle", pipe.store.conn)

    feats = transform(test_rows, bundle.prep)
    batch = assess(bundle.predict(feats), feats, bundle.prep.signal_cols, CFG)
    batch = batch.sort_values(["unit", "cycle"]).reset_index(drop=True)
    for col in ["rul_pred", "rul_lo", "rul_hi", "anomaly_score"]:
        np.testing.assert_allclose(live[col], batch[col], rtol=1e-9, atol=1e-9, err_msg=col)
    assert (live.trusted.astype(bool).to_numpy() == batch.trusted.to_numpy()).all()
    assert (live.anomaly_persistent.astype(bool).to_numpy() == batch.anomaly_persistent.to_numpy()).all()


def test_file_input_and_duplicate_rejection(pipe, test_rows, tmp_path):
    f = tmp_path / "unit3.txt"
    test_rows[test_rows.unit == 3].head(40).to_csv(f, sep=" ", header=False, index=False)
    assert pipe.run(f).rejected is None
    again = pipe.run(f)
    assert again.rejected and "already ingested" in again.rejected


def test_bad_file_never_reaches_model(pipe, tmp_path):
    f = tmp_path / "broken.txt"
    f.write_text("1 1 0.0 0.0\n1 2 0.0 0.0\n", encoding="utf-8")
    res = pipe.run(f)
    assert res.rejected and "expected 26 columns" in res.rejected
    assert pipe.store.conn.execute("SELECT COUNT(*) FROM sensor_readings").fetchone()[0] == 0
    assert pipe.store.conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0] == 0


def test_midlife_upload_goes_to_review(pipe, test_rows):
    part = test_rows[(test_rows.unit == 42) & (test_rows.cycle > 100)]
    pipe.run(part, source_name="midlife")
    latest = pipe.store.latest_predictions().iloc[0]
    assert not latest.trusted and "incomplete history" in latest.reason
