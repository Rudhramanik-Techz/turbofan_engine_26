"""Reliability rules, triage rules and work-order lifecycle in SQLite."""
import sqlite3

import numpy as np
import pandas as pd
import pytest

from src.config import load_config
from src.reliability import allowed_width, assess
from src.store import Store
from src.triage import TriageAgent

CFG = load_config()
SIG = ["s_2", "s_3"]


def _pred(unit=1, cycle=50, rul=30.0, width=10.0, persistent=False, trusted=True):
    return pd.Series(dict(unit=unit, cycle=cycle, rul_pred=rul, rul_lo=rul - width / 2, rul_hi=rul + width / 2,
                          anomaly_persistent=persistent, trusted=trusted))


@pytest.fixture
def agent(tmp_path):
    return TriageAgent(Store(tmp_path / "t.db"))


# ---------------------------------------------------------------- reliability
def test_allowed_width_is_relative_with_floor():
    np.testing.assert_allclose(allowed_width([5, 20, 50, 100], CFG), [20, 20, 30, 60])


def _frames(n=10, width=10.0, rul=30.0, missing=0, z=0.5):
    feats = pd.DataFrame({"unit": 1, "cycle": np.arange(1, n + 1), "dq_missing": missing, "s_2": z, "s_3": 0.0})
    pred = pd.DataFrame({"unit": 1, "cycle": feats.cycle, "rul_pred": rul, "rul_lo": rul - width / 2,
                         "rul_hi": rul + width / 2, "interval_width": width})
    return pred, feats


def test_trusted_when_all_checks_pass():
    out = assess(*_frames(), SIG, CFG)
    assert out.trusted.iloc[-1] and out.reason.iloc[-1] == ""


@pytest.mark.parametrize("kwargs, text", [
    (dict(width=40.0), "wide interval"),
    (dict(missing=1), "missing sensor data"),
    (dict(z=9.0), "out of training range"),
])
def test_review_reasons(kwargs, text):
    out = assess(*_frames(**kwargs), SIG, CFG)
    assert not out.trusted.iloc[-1] and text in out.reason.iloc[-1]


def test_short_history_and_stale_model():
    out = assess(*_frames(n=3), SIG, CFG, model_stale=True)
    assert "short history" in out.reason.iloc[-1] and "stale" in out.reason.iloc[-1]


# ---------------------------------------------------------------- triage rules
@pytest.mark.parametrize("rul, anomaly, expected", [
    (15, False, "P1"), (15, True, "P1"), (40, True, "P2"), (40, False, "P3"),
    (90, False, "P3"), (120, True, "P3"), (120, False, None),
])
def test_classify(agent, rul, anomaly, expected):
    assert agent.classify(rul, anomaly)[0] == expected


def test_untrusted_never_creates_order(agent):
    assert agent.handle(_pred(rul=5, trusted=False)).outcome == "review"
    assert agent.store.orders().empty


def test_one_order_escalated_never_downgraded(agent):
    assert agent.handle(_pred(cycle=10, rul=90)).outcome == "created"          # P3
    assert agent.handle(_pred(cycle=11, rul=85)).outcome == "unchanged"
    assert agent.handle(_pred(cycle=12, rul=40, persistent=True)).outcome == "escalated"   # P2
    assert agent.handle(_pred(cycle=13, rul=15)).outcome == "escalated"        # P1
    assert agent.handle(_pred(cycle=14, rul=60)).outcome == "unchanged"        # no downgrade
    orders = agent.store.orders()
    assert len(orders) == 1 and orders.iloc[0].severity == "P1" and orders.iloc[0].status == "escalated"
    assert agent.store.events().event.tolist() == ["created", "escalated", "escalated"]


def test_new_order_after_close(agent):
    agent.handle(_pred(cycle=10, rul=15))
    agent.store.close_order(int(agent.store.orders().id.iloc[0]))
    assert agent.handle(_pred(cycle=20, rul=15)).outcome == "created"
    assert len(agent.store.orders()) == 2 and len(agent.store.orders(open_only=True)) == 1


def test_database_enforces_one_open_order(agent):
    agent.store.create_order(1, 10, "P3", 90, 80, 100, "x")
    with pytest.raises(sqlite3.IntegrityError):
        agent.store.create_order(1, 11, "P1", 10, 5, 15, "y")
