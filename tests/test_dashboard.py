"""Smoke test: the dashboard script runs without exceptions against a store with data."""
import shutil

import pytest
from streamlit.testing.v1 import AppTest

from src.config import ROOT, load_config, path


@pytest.fixture
def app(tmp_path, monkeypatch):
    cfg = load_config()
    db = path(cfg, "db_path")
    if not db.exists():
        pytest.skip("no store yet; run a replay first")
    return AppTest.from_file(str(ROOT / "app" / "dashboard.py"), default_timeout=120)


def test_dashboard_renders(app):
    app.run()
    assert not app.exception, [e.value for e in app.exception]
    assert app.title[0].value.startswith("Fleet health")
    assert len(app.tabs) == 4


def test_engine_slider_and_follow_toggle(app):
    app.run()
    if not app.selectbox:
        pytest.skip("store is empty")
    app.toggle(key="engine_follow").set_value(False).run()
    s = app.slider(key="engine_cycle")
    s.set_value(s.min).run()
    assert not app.exception, [e.value for e in app.exception]
    assert any("RUL" in m.value for m in app.markdown)
