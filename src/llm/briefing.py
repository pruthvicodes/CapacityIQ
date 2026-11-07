"""Module 6b: plain-language operational briefing (Gemini, with a safe fallback).

Rule from the project plan: the LLM only PHRASES numbers we computed; it never
predicts or invents numbers. We enforce that in code:
  1. Only aggregate, de-identified facts are sent (no patient-level data).
  2. After generation, every number in the text is checked against the facts.
  3. If there is no API key, the call fails, or an unverified number appears,
     we return a deterministic template briefing instead.
"""
import os
import re
import time

DEFAULT_MODEL = "gemini-3.8-flash,gemini-3.5-flash-lite"   # tried in order; override with GEMINI_MODEL
_NUM = re.compile(r"\d+(?:\.\d+)?")
_TRANSIENT = ("503", "504", "429", "UNAVAILABLE", "DEADLINE_EXCEEDED",
              "RESOURCE_EXHAUSTED")   # temporary: retry, then try the next model


def facts_to_lines(facts: dict) -> list:
    """Turn the computed facts into short factual lines (the only source of numbers)."""
    f = facts
    lines = [f"Forecast: about {f['expected_daily_arrivals']} ED arrivals per day "
             f"(forecast error about {f['forecast_mape_pct']}%)."]
    for b in f["beds"]:
        lines.append(f"{b['bed_type']} beds: {b['used']} of {b['capacity']} used, "
                     f"{b['unmet']} patient{'' if b['unmet'] == 1 else 's'} without a bed.")
    if "total_unmet" in f:
        lines.append(f"Total admitted patients without a bed: {f['total_unmet']}.")
    for s in f["staffing"]:
        gap = s.get("gap")
        extra = f", short by {-gap}" if gap is not None and gap < 0 else ""
        lines.append(f"{s['scenario']} {s['shift']} shift: {s['required']} nurses needed, "
                     f"{s['available']} available ({s['status']}{extra}).")
    lines.append(f"Admission model AUC: {f['admission_auc']}.")
    return lines


def template_briefing(facts: dict) -> str:
    """Deterministic fallback briefing built only from the facts."""
    return "Operational briefing (template)\n- " + "\n- ".join(facts_to_lines(facts))


def build_prompt(facts: dict) -> str:
    return (
        "You are writing a short operational briefing for an emergency department "
        "administrator. Use ONLY the facts below. Do not add, estimate, round "
        "differently, calculate or invent any number; every number must be copied from the facts. Do not give clinical advice. "
        "Highlight shortages first. Plain English, at most 120 words.\n\nFacts:\n- "
        + "\n- ".join(facts_to_lines(facts))
    )


def unverified_numbers(text: str, facts: dict) -> list:
    """Numbers in the text that do not appear anywhere in the facts."""
    allowed = set(_NUM.findall(" ".join(facts_to_lines(facts))))
    return sorted({n for n in _NUM.findall(text) if n not in allowed})


def _ask(client, model: str, prompt: str, thinking: str = None) -> str:
    """One model call. `thinking='low'` makes reasoning models answer much faster;
    if a model rejects that setting, fall back to a plain call."""
    if thinking:
        try:
            from google.genai import types
            cfg = types.GenerateContentConfig(
                thinking_config=types.ThinkingConfig(thinking_level=thinking))
            return client.models.generate_content(model=model, contents=prompt, config=cfg).text
        except Exception as e:
            if any(t in str(e) for t in _TRANSIENT):
                raise                         # busy: let the caller move to the next model
    return client.models.generate_content(model=model, contents=prompt).text


def generate_briefing(facts: dict, api_key: str = None, model: str = None,
                      client=None, timeout_ms: int = 60000,
                      retries: int = 1, backoff_s: float = 3.0,
                      thinking: str = None) -> dict:
    """Return {'text', 'source', 'unverified', 'error'}; never raises.

    `model` may be a comma-separated list: each model is tried in order, moving to
    the next one when the current one is temporarily overloaded.
    """
    api_key = api_key or os.getenv("GEMINI_API_KEY")
    models = [m.strip() for m in (model or os.getenv("GEMINI_MODEL") or DEFAULT_MODEL).split(",") if m.strip()]
    thinking = thinking or os.getenv("GEMINI_THINKING", "low")
    if client is None and not api_key:
        return {"text": template_briefing(facts), "source": "template",
                "unverified": [], "error": "no GEMINI_API_KEY set"}
    try:
        if client is None:
            from google import genai
            from google.genai import types
            client = genai.Client(api_key=api_key,
                                  http_options=types.HttpOptions(timeout=timeout_ms))
        text, used, last = None, None, None
        for m in models:
            for attempt in range(retries + 1):
                try:
                    text = _ask(client, m, build_prompt(facts), thinking)
                    used = m
                    break
                except Exception as e:
                    if not any(t in str(e) for t in _TRANSIENT):
                        raise                    # bad key / bad model name: stop
                    last = e
                    if attempt < retries:
                        time.sleep(backoff_s * (attempt + 1))
            if used:
                break
        if not used:
            raise last
    except Exception as e:                      # all models down, bad key, network
        return {"text": template_briefing(facts), "source": "template",
                "unverified": [], "error": f"{type(e).__name__}: {e}"}
    bad = unverified_numbers(text or "", facts)
    if bad or not text:
        return {"text": template_briefing(facts), "source": "template",
                "unverified": bad, "error": "LLM output rejected (unverified numbers)"}
    return {"text": text.strip(), "source": f"gemini:{used}", "unverified": [], "error": None}
