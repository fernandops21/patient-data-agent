"""The conversational agent: a LangChain tool-calling agent over the tools in tools.py."""
import os
from pathlib import Path

from langchain.agents import create_agent
from langchain_core.messages import AIMessage, ToolMessage

from patient_data_agent.config import AWS_REGION, LLM_MODEL, LLM_PROVIDER, SQL_BACKEND
from patient_data_agent.data import CATEGORICAL, NUMERIC, TARGET_LAB, TARGET_CLASS
from patient_data_agent.tools import ALL_TOOLS

DIALECT = {"duckdb": "DuckDB", "athena": "Trino (Amazon Athena)"}[SQL_BACKEND]
COLUMNS = "\n".join([f"- {c} (number)" for c in NUMERIC + [TARGET_LAB]] +
                    [f"- {c}: one of {levels}" for c, levels in CATEGORICAL.items()] +
                    [f"- {TARGET_CLASS}: one of ['A', 'B', 'C', 'D']", "- patient_id: text, e.g. 'P00042'"])

SYSTEM_PROMPT = (Path(__file__).parent / "prompts" / "system.md").read_text(encoding="utf-8").format(DIALECT=DIALECT, COLUMNS=COLUMNS)


def get_chat_model(provider: str = LLM_PROVIDER):
    if provider == "bedrock":  # not verified on the free-plan AWS account, which blocks Anthropic models on Bedrock
        from langchain_aws import ChatBedrockConverse
        return ChatBedrockConverse(model=os.getenv("BEDROCK_MODEL", f"us.anthropic.{LLM_MODEL}"), region_name=AWS_REGION)
    from langchain_anthropic import ChatAnthropic
    return ChatAnthropic(model=LLM_MODEL, max_tokens=4096)


def build_agent(provider: str | None = None):
    return create_agent(get_chat_model(provider or LLM_PROVIDER), ALL_TOOLS, system_prompt=SYSTEM_PROMPT)


def ask(agent, messages: list) -> dict:
    """Run one turn. `messages` is the whole chat so far, ideally the `messages` returned by the previous call:
    it keeps earlier tool calls and results, so the model can see where every earlier number came from."""
    history = agent.invoke({"messages": messages})["messages"]
    new = history[len(messages):]
    calls = {c["id"]: c for m in new if isinstance(m, AIMessage) for c in m.tool_calls}
    steps = [{"tool": calls[m.tool_call_id]["name"], "input": calls[m.tool_call_id]["args"], "output": m.content}
             for m in new if isinstance(m, ToolMessage)]
    usage = [m.usage_metadata or {} for m in new if isinstance(m, AIMessage)]
    return {"answer": str(new[-1].text), "steps": steps, "messages": history,
            "usage": {k: sum(u.get(k, 0) for u in usage) for k in ("input_tokens", "output_tokens")}}
