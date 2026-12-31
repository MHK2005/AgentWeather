"""Smoke tests: every dashboard section renders without an exception, on a trained demo city."""
import pytest
from streamlit.testing.v1 import AppTest

from pathlib import Path
APP = str(Path(__file__).resolve().parents[1] / "app.py")
PAGES = ["Overview", "24-Hour Forecast", "Air Quality Intelligence", "Weather Analytics", "AI Weather Report",
         "Agent Activity", "Model Performance", "SHAP Explainability", "Drift Monitoring", "System Logs"]


@pytest.fixture()
def trained_app(trained_env, monkeypatch):
    """trained_env (conftest) already points config at a temp storage holding a trained demo city."""
    from backend import services
    services.remember_city(trained_env["city"])
    return trained_env["city"]["name"]


@pytest.mark.parametrize("page", PAGES)
def test_page_renders(trained_app, page):
    at = AppTest.from_file(APP, default_timeout=120)
    at.session_state["city"] = trained_app
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    at.sidebar.radio(key="page").set_value(page).run()
    assert not at.exception, f"{page}: {[e.value for e in at.exception]}"


def test_empty_city_shows_setup(tmp_env):
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    assert not at.exception
    assert any("Set up this city" in m.value for m in at.markdown)
