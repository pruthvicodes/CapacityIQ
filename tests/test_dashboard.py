"""Headless test of the Streamlit dashboard: runs the script like a browser would."""
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "dashboard" / "app.py")


def _arrivals_card(at):
    """HTML of the 'Expected arrivals' KPI card on the Overview tab."""
    return next(m.value for m in at.markdown if "Expected arrivals / day" in m.value)


def test_dashboard_loads_without_errors():
    at = AppTest.from_file(APP, default_timeout=300).run()
    assert not at.exception
    assert len(at.tabs) == 7
    html = " ".join(m.value for m in at.markdown)
    for label in ["Expected arrivals / day", "ICU demand vs capacity",
                  "Admitted patients without a bed", "Shifts short of nurses"]:
        assert label in html


def test_surge_slider_changes_plan():
    at = AppTest.from_file(APP, default_timeout=300).run()
    base = _arrivals_card(at)
    at.slider[0].set_value(30).run()
    assert not at.exception
    assert _arrivals_card(at) != base
    assert "What-if: +30% surge" in " ".join(m.value for m in at.markdown)


def test_admission_form_predicts():
    at = AppTest.from_file(APP, default_timeout=300).run()
    at.button[0].click().run()                 # form submit "Predict admission"
    assert not at.exception
    assert any("Probability of admission" in m.label for m in at.metric)
