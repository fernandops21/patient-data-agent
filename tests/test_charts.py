from patient_data_agent.charts import chart_data, wants_chart


def step(csv: str) -> dict:
    return {"tool": "query_patients", "input": {"sql": "..."}, "output": csv}


def test_categories_with_numbers_become_a_chart():
    df = chart_data([step("outcome_class,patients\nA,3810\nB,3256\nC,777\nD,2157\n")])
    assert list(df.index) == ["A", "B", "C", "D"] and list(df.columns) == ["patients"]


def test_several_numeric_columns_are_not_charted():
    # counts next to averages on one axis would hide the averages
    assert chart_data([step("readmitted,patients,avg_glucose\n0,8200,105.1\n1,1800,104.8\n")]) is None


def test_single_number_is_not_charted():
    assert chart_data([step("smokers\n2961\n")]) is None


def test_errors_and_other_tools_are_ignored():
    assert chart_data([step("SQL error: boom")]) is None
    assert chart_data([{"tool": "search_documents", "input": {}, "output": "{}"}]) is None
    assert chart_data([]) is None


def test_chart_only_when_the_question_asks_for_one():
    assert wants_chart("Show me a bar chart of patients per outcome class")
    assert wants_chart("Plot smokers by sex")
    assert wants_chart("gráfico de fumantes")
    assert not wants_chart("How many patients are in each outcome class?")
