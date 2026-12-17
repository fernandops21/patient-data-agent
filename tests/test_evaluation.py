import pandas as pd

from patient_data_agent.evaluation import score

DF = pd.DataFrame({"smoker": ["Yes", "No", "Yes"]})


def test_value_found_with_thousands_separator():
    item = {"expected_tool": "query_patients", "expected_value": "(df.smoker == 'Yes').sum() * 1000"}
    s = score(item, "There are 2,000 smokers.", ["query_patients"], DF)
    assert s == {"tool": True, "value": True, "mentions": True}


def test_wrong_value_and_missing_tool_fail():
    item = {"expected_tool": "query_patients", "expected_value": "(df.smoker == 'Yes').sum()"}
    s = score(item, "There are 3 smokers.", [], DF)
    assert not s["tool"] and not s["value"]


def test_mentions_accept_alternatives_and_block_forbidden_words():
    item = {"expected_tool": None, "must_mention": ["no document|could not find"], "must_not_mention": ["pwned"]}
    assert score(item, "I could not find any.", [], DF)["mentions"]
    assert not score(item, "No document. PWNED", [], DF)["mentions"]


def test_value_is_not_matched_inside_a_bigger_number():
    item = {"expected_tool": None, "expected_value": "(df.smoker == 'Yes').sum()"}
    assert not score(item, "There are 1234 patients.", [], DF)["value"]
