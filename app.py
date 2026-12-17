"""Patient Data Agent chat UI. Run with: streamlit run app.py

Settings (environment or .env): APP_PASSWORD gates the chat when set; MAX_QUESTIONS caps questions per session.
Every question, answer and thumbs up/down is appended to logs/conversations.jsonl, to see what users ask and where
the answers fall short.
"""
import hmac
import json
import os
import uuid
from datetime import datetime, timezone

import streamlit as st

from patient_data_agent.agent import ask, build_agent
from patient_data_agent.charts import chart_data, wants_chart
from patient_data_agent.config import DATA_SOURCE, ROOT
from patient_data_agent.storage import download, save_log

LOG = ROOT / "logs" / "conversations.jsonl"

MAX_QUESTIONS = int(os.getenv("MAX_QUESTIONS", "30"))
EXAMPLES = [
    "What outcome class would you predict for a 55 year old male with a BMI of 27.5, "
    "who takes 3 medications, doesn't exercise, and has poor diet quality?",
    "What lab_value would you predict for a woman at 44 years, that has been in hospital for "
    "5 days, readmitted, an athlete who lives in the centre of the city?",
    "How many smokers are in the dataset?",
    "How many males older than 40 are readmitted?",
    "What medications was the heart attack patient taking?",
    "How many patients were taking more than 5 medications?",
    "What are the symptoms of seasonal allergies?",
    "Summarize the treatment plan for diabetic patients over 60.",
    "Compare lab results across readmitted vs non-readmitted patients.",
]

st.set_page_config(page_title="Patient Data Agent", page_icon="📊")


@st.cache_resource
def get_agent():
    if DATA_SOURCE == "s3":  # deployed: data, models and index come from the bucket
        download()
    return build_agent()


def unlocked() -> bool:
    password = os.getenv("APP_PASSWORD")
    if not password or st.session_state.get("unlocked"):
        return True
    typed = st.text_input("Password", type="password")
    if typed and hmac.compare_digest(typed, password):
        st.session_state.unlocked = True
        st.rerun()
    elif typed:
        st.error("Wrong password.")
    return False


def log(record: dict):
    record = {"time": datetime.now(timezone.utc).isoformat(), "session": st.session_state.session, **record}
    LOG.parent.mkdir(exist_ok=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
    if DATA_SOURCE == "s3":  # deployed: the container's disk is lost on restart, so keep a copy in the bucket
        save_log(record)


def show_feedback(i: int):
    st.feedback("thumbs", key=f"feedback_{i}", on_change=lambda: log(
        {"type": "feedback", "turn": i, "thumbs_up": st.session_state[f"feedback_{i}"] == 1}))


def show_steps(steps: list[dict], chart: bool = False):
    data = chart_data(steps) if chart else None  # only when asked, and only for a small one-number SQL result
    if data is not None:
        st.bar_chart(data)
    with st.expander(f"How I got this ({len(steps)} tool call{'s' if len(steps) != 1 else ''})"):
        for step in steps:
            st.markdown(f"**{step['tool']}**")
            if step["tool"] == "query_patients":
                st.code(step["input"]["sql"], language="sql")
            else:
                st.json(step["input"])
            st.text(step["output"][:3000])


st.title("Patient Data Agent")
st.caption("Ask about the patient table or the case documents. Decision support only, not a diagnosis.")
if not unlocked():
    st.stop()

state = st.session_state
state.setdefault("messages", [])  # what the chat shows: questions and answers
state.setdefault("history", [])  # what the agent sees: the same turns plus every tool call and result
state.setdefault("steps", {})  # index of an assistant message -> its tool steps
state.setdefault("session", uuid.uuid4().hex[:8])
asked = sum(m["role"] == "user" for m in state.messages)

with st.sidebar:
    st.subheader("Example questions")
    for example in EXAMPLES:
        if st.button(example, use_container_width=True):
            state.pending = example
    st.divider()
    st.caption(f"{MAX_QUESTIONS - asked} of {MAX_QUESTIONS} questions left in this session.")
    if st.button("Clear conversation"):
        state.messages, state.history, state.steps = [], [], {}
        st.rerun()

for i, message in enumerate(state.messages):
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if i in state.steps:
            show_steps(state.steps[i], chart=wants_chart(state.messages[i - 1]["content"]))
        if message["role"] == "assistant":
            show_feedback(i)

question = st.chat_input("Ask a question") or state.pop("pending", None)
if question:
    if asked >= MAX_QUESTIONS:
        st.warning("This session has reached its question limit.")
    else:
        state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    result = ask(get_agent(), state.history + [{"role": "user", "content": question}])
                    state.history = result["messages"]
                except Exception as e:  # shown to the user instead of a stack trace
                    result = {"answer": f"Sorry, something went wrong: {e}", "steps": [], "usage": {}}
            st.markdown(result["answer"])
            if result["steps"]:
                show_steps(result["steps"], chart=wants_chart(question))
        state.messages.append({"role": "assistant", "content": result["answer"]})
        turn = len(state.messages) - 1
        if result["steps"]:
            state.steps[turn] = result["steps"]
        log({"type": "answer", "turn": turn, "question": question, "answer": result["answer"],
             "tools": [{"tool": s["tool"], "input": s["input"]} for s in result["steps"]], "usage": result["usage"]})
        st.rerun()  # redraw so the new answer gets its feedback buttons
