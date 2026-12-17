"""Effect sizes used in the EDA: a p-value says whether an association exists, these say how big it is."""
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency


def cramers_v(x: pd.Series, y: pd.Series) -> float:
    # Association between two categoricals, 0 (none) to 1 (perfect). No Yates/bias correction.
    table = pd.crosstab(x, y)
    chi2 = chi2_contingency(table, correction=False)[0]
    return float(np.sqrt(chi2 / (table.values.sum() * (min(table.shape) - 1))))


def epsilon_squared(h: float, n: int) -> float:
    # Kruskal-Wallis effect size: share of rank variance explained by the groups.
    return h / (n - 1)
