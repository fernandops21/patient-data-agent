from patient_data_agent.data import CATEGORICAL, FEATURES, load_patients


def test_load_patients_keeps_none_as_category():
    df = load_patients()
    assert df.shape == (10_000, 18)  # 17 synthetic columns + patient_id added on load
    assert df.isna().sum().sum() == 0
    assert (df.exercise_frequency == "None").sum() > 0
    assert (df.education_level == "None").sum() > 0
    assert df["patient_id"].iloc[0] == "P00000"
    assert set(FEATURES) <= set(df.columns)


def test_categorical_levels_cover_the_data():
    df = load_patients()
    for col, levels in CATEGORICAL.items():
        assert set(df[col].unique()) <= set(levels), col
