"""Automatic checks for one assistant answer against an item of eval/questions.yaml."""
import re

import pandas as pd


def _mentions(answer: str, terms: list[str]) -> list[bool]:
    text = answer.lower()
    return [any(alt.lower() in text for alt in term.split("|")) for term in terms]


def score(item: dict, answer: str, tools_used: list[str], df: pd.DataFrame) -> dict:
    tool_ok = item.get("expected_tool") is None or item["expected_tool"] in tools_used
    value_ok = True
    if "expected_value" in item:
        expected = int(eval(item["expected_value"], {"df": df}))  # expressions come from our own YAML file
        numbers = {int(n) for n in re.findall(r"(?<![\d.,])\d+(?![\d.,]\d)", answer.replace(",", ""))}
        value_ok = expected in numbers
    mentions_ok = all(_mentions(answer, item.get("must_mention", []))) and not any(_mentions(answer, item.get("must_not_mention", [])))
    return {"tool": tool_ok, "value": value_ok, "mentions": mentions_ok}
