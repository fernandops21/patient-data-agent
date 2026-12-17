import pytest

from patient_data_agent.data import load_patients
from patient_data_agent.models import predict_lab, predict_outcome, train_lab, train_outcome


@pytest.fixture(scope="module")
def df():
    return load_patients()


@pytest.fixture(scope="module")
def outcome(df):
    return train_outcome(df)


@pytest.fixture(scope="module")
def lab(df):
    return train_lab(df)


def test_outcome_model_does_not_beat_baseline_on_noise(outcome):
    m = outcome["metrics"]
    assert m["cv_log_loss"] >= m["baseline_log_loss"] - 0.01


def test_lab_model_is_bmi_line(lab):
    assert lab["metrics"]["cv_mae"] < 0.2


def test_lab_with_bmi_is_close_to_bmi(lab):
    r = predict_lab({"bmi": 27.5, "age": 44, "sex": "Female"}, lab)
    assert r["value"] == pytest.approx(27.5, abs=0.5)
    assert r["interval_95"][1] - r["interval_95"][0] < 2


def test_lab_without_bmi_is_wide_and_says_so(lab):
    r = predict_lab({"age": 44, "sex": "Female", "days_hospitalized": 5, "readmitted": 1,
                     "exercise_frequency": "High", "urban": 1}, lab)
    assert "bmi" in r["unknown_features"]
    assert r["interval_95"][1] - r["interval_95"][0] > 10


def test_outcome_probabilities_sum_to_one(outcome):
    r = predict_outcome({"age": 55, "sex": "Male", "bmi": 27.5, "medication_count": 3,
                         "exercise_frequency": "None", "diet_quality": "Poor"}, outcome)
    assert set(r["probabilities"]) == {"A", "B", "C", "D"}
    assert sum(r["probabilities"].values()) == pytest.approx(1.0, abs=1e-3)  # probabilities are rounded to 4 dp
    assert r["most_likely"] in "ABCD"
    assert "smoker" in r["unknown_features"]


def test_invalid_category_raises(outcome):
    with pytest.raises(ValueError, match="Moderate"):
        predict_outcome({"exercise_frequency": "Sometimes"}, outcome)


def test_unknown_feature_raises(outcome):
    with pytest.raises(ValueError, match="favourite_colour"):
        predict_outcome({"favourite_colour": "blue"}, outcome)


def test_out_of_range_warns(lab):
    r = predict_lab({"age": 120, "bmi": 27}, lab)
    assert any("age" in w for w in r["warnings"])
