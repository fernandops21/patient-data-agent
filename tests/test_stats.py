import numpy as np
import pandas as pd
import pytest

from patient_data_agent.stats import cramers_v, epsilon_squared


def test_cramers_v_perfect_and_null():
    x = pd.Series(list("ab" * 500))
    assert cramers_v(x, x) == pytest.approx(1.0)
    rng = np.random.default_rng(0)
    assert cramers_v(x, pd.Series(rng.choice(list("ab"), 1000))) < 0.1


def test_epsilon_squared():
    assert epsilon_squared(h=9.0, n=10) == pytest.approx(1.0)
    assert epsilon_squared(h=0.0, n=100) == 0.0
