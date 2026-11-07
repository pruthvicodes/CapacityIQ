"""Tests for Module 6b briefing guardrails (no network: uses fake clients)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from llm.briefing import generate_briefing, template_briefing, unverified_numbers

FACTS = {
    "expected_daily_arrivals": 156, "forecast_mape_pct": 7.3, "admission_auc": 0.84,
    "beds": [{"bed_type": "ICU", "used": 6, "capacity": 6, "unmet": 8}],
    "staffing": [{"scenario": "+20% surge", "shift": "Day", "required": 21,
                  "available": 20, "status": "shortage"}],
}


class _Resp:
    def __init__(self, text): self.text = text


class FakeClient:
    """Mimics google-genai: client.models.generate_content(...).text"""
    def __init__(self, text=None, fail=False):
        self._text, self._fail, self.models = text, fail, self

    def generate_content(self, model, contents, config=None):
        if self._fail:
            raise TimeoutError("simulated timeout")
        return _Resp(self._text)


def test_no_key_uses_template(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    out = generate_briefing(FACTS)
    assert out["source"] == "template" and "156" in out["text"]


def test_faithful_llm_text_is_accepted():
    text = "ICU is full: 6 of 6 beds used and 8 patients without a bed. Day shift needs 21 nurses but has 20."
    out = generate_briefing(FACTS, client=FakeClient(text))
    assert out["source"].startswith("gemini") and out["unverified"] == []


def test_invented_number_is_rejected():
    out = generate_briefing(FACTS, client=FakeClient("Expect 240 patients tomorrow."))
    assert out["source"] == "template"
    assert "240" in out["unverified"]


def test_api_failure_falls_back():
    out = generate_briefing(FACTS, client=FakeClient(fail=True))
    assert out["source"] == "template" and "TimeoutError" in out["error"]


def test_template_contains_only_fact_numbers():
    assert unverified_numbers(template_briefing(FACTS), FACTS) == []


class FlakyClient(FakeClient):
    """Fails with a 503 once, then succeeds."""
    def __init__(self, text):
        super().__init__(text)
        self.calls = 0

    def generate_content(self, model, contents, config=None):
        self.calls += 1
        if self.calls == 1:
            raise RuntimeError("503 UNAVAILABLE high demand")
        return _Resp(self._text)


def test_transient_error_is_retried():
    client = FlakyClient("ICU is full: 6 of 6 beds used and 8 patients without a bed.")
    out = generate_briefing(FACTS, client=client, backoff_s=0)
    assert client.calls == 2 and out["source"].startswith("gemini")


class BusyFirstModel(FakeClient):
    """First model is always overloaded; the backup model answers."""
    def generate_content(self, model, contents, config=None):
        if model == "busy-model":
            raise RuntimeError("503 UNAVAILABLE high demand")
        return _Resp(self._text)


def test_falls_back_to_next_model():
    client = BusyFirstModel("ICU is full: 6 of 6 beds used and 8 patients without a bed.")
    out = generate_briefing(FACTS, client=client, model="busy-model,backup-model", backoff_s=0)
    assert out["source"] == "gemini:backup-model"
