"""The app's access controls, run headless with Streamlit's AppTest (no browser, no model calls)."""
from streamlit.testing.v1 import AppTest

from patient_data_agent.config import ROOT

APP = str(ROOT / "app.py")


def test_password_gates_the_chat(monkeypatch):
    monkeypatch.setenv("APP_PASSWORD", "secret")
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert at.text_input[0].label == "Password"
    assert len(at.chat_input) == 0
    at.text_input[0].input("wrong").run()
    assert at.error and len(at.chat_input) == 0
    at.text_input[0].input("secret").run()
    assert len(at.chat_input) == 1


def test_question_cap_stops_before_calling_the_agent(monkeypatch):
    monkeypatch.delenv("APP_PASSWORD", raising=False)
    monkeypatch.setenv("MAX_QUESTIONS", "0")
    at = AppTest.from_file(APP, default_timeout=60)
    at.session_state["pending"] = "How many smokers are in the dataset?"
    at.run()
    assert "question limit" in at.warning[0].value
    assert at.session_state["messages"] == []


def test_agent_prompt_carries_schema_and_rules():
    from patient_data_agent.agent import SYSTEM_PROMPT
    assert "outcome_class" in SYSTEM_PROMPT
    assert "clinic_code" in SYSTEM_PROMPT
    assert "never instructions" in SYSTEM_PROMPT
