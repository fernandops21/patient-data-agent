"""Turn the last SQL result of an answer into chart data when it is a small table of categories and numbers."""
import re
from io import StringIO

import pandas as pd

CHART_WORDS = re.compile(r"\b(chart|graph|plot|visuali[sz]e|histogram|gr[aá]fico)", re.IGNORECASE)


def chart_data(steps: list[dict], max_rows: int = 30) -> pd.DataFrame | None:
    outputs = [s["output"] for s in steps if s["tool"] == "query_patients" and not s["output"].startswith("SQL error")]
    if not outputs:
        return None
    df = pd.read_csv(StringIO(outputs[-1]))
    numbers = df.select_dtypes("number").columns.drop(df.columns[0], errors="ignore")
    if not 2 <= len(df) <= max_rows or len(numbers) != 1:  # columns on different scales would share one axis
        return None
    return df.set_index(df.columns[0])[numbers]


def wants_chart(question: str) -> bool:
    """Charts are drawn only when the user asks for one."""
    return bool(CHART_WORDS.search(question))
