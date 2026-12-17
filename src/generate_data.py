"""Seeded synthetic data for the patient-data-agent case study.

Two datasets with identical columns and (by construction) near-identical
marginal distributions. They differ only in how the two targets are generated:

- ``noise``:  ``outcome_class`` is drawn independently of every feature, and
  ``lab_value`` is a near-copy of ``bmi`` (bmi + tiny noise) -- a leakage-style
  artefact. Several features also follow textbook distributions exactly
  (uniform age, single-Poisson counts), which is itself a red flag in
  supposedly real clinical data.
- ``signal``: ``outcome_class`` depends on smoking, age, exercise and bmi
  through a multinomial logit, and ``lab_value`` depends on several features
  with realistic noise.

Everything here is synthetic and generated from the seed below; no real or
third-party data is used anywhere in this project.
"""
import numpy as np
import pandas as pd

SEED = 11
N = 10_000
CLASSES = ["A", "B", "C", "D"]
CLASS_SHARES = [0.38, 0.32, 0.08, 0.22]


def _features(rng: np.random.Generator, n: int) -> pd.DataFrame:
    df = pd.DataFrame({
        "age": rng.integers(18, 90, n),                                   # uniform 18-89
        "sex": rng.choice(["Female", "Male"], n),
        "smoker": rng.choice(["No", "Yes"], n, p=[0.72, 0.28]),
        "readmitted": rng.choice([0, 1], n, p=[0.82, 0.18]),
        "urban": rng.choice([0, 1], n, p=[0.35, 0.65]),
        "clinic_code": rng.choice(["C1", "C2", "C3", "C4", "C5"], n),
        "exercise_frequency": rng.choice(["None", "Low", "Moderate", "High"], n,
                                         p=[0.30, 0.32, 0.24, 0.14]),
        "diet_quality": rng.choice(["Poor", "Average", "Good"], n, p=[0.28, 0.45, 0.27]),
        "income_bracket": rng.choice(["Low", "Middle", "High"], n, p=[0.34, 0.44, 0.22]),
        "education_level": rng.choice(["None", "Primary", "Secondary", "Tertiary"], n,
                                      p=[0.12, 0.30, 0.36, 0.22]),
        "bmi": rng.normal(27.0, 4.9, n).round(2),
        "glucose": rng.normal(105, 18, n).round(1),
        "protein_ratio": rng.uniform(0.8, 2.2, n).round(3),              # uniform
        "medication_count": rng.poisson(3.0, n),                          # single Poisson
        "days_hospitalized": rng.poisson(5.0, n),                         # single Poisson
    })
    return df


def make_noise(seed: int = SEED, n: int = N) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = _features(rng, n)
    df["outcome_class"] = rng.choice(CLASSES, n, p=CLASS_SHARES)          # independent of X
    df["lab_value"] = (df["bmi"] + rng.normal(0, 0.1, n)).round(3)       # near-copy of bmi
    return df


def make_signal(seed: int = SEED, n: int = N) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = _features(rng, n)
    # Multinomial logit: severity (B<C<D vs A) rises with smoking, age and bmi,
    # falls with exercise. Intercepts chosen so class shares stay close to the
    # noise variant, keeping the two datasets visually comparable.
    smoker = (df["smoker"] == "Yes").astype(float)
    exercise = df["exercise_frequency"].map({"None": 0, "Low": 1, "Moderate": 2, "High": 3})
    age_c = (df["age"] - 55) / 20.0
    bmi_c = (df["bmi"] - 27) / 5.0
    base = np.log(np.array(CLASS_SHARES[1:]) / CLASS_SHARES[0])  # intercepts for B, C, D
    severity = 0.9 * smoker + 0.55 * age_c + 0.45 * bmi_c - 0.35 * exercise
    # Class C is the rarest and most severe, then D, then B (shares stay A>B>D>C).
    strength = {"B": 0.35, "C": 1.05, "D": 0.70}
    logits = np.column_stack([np.zeros(n)] +
                             [base[i] + strength[CLASSES[i + 1]] * severity for i in range(3)])
    probs = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    df["outcome_class"] = [CLASSES[i] for i in
                           (np.cumsum(probs, axis=1) < rng.random(n)[:, None]).sum(axis=1)]
    df["lab_value"] = (10 + 0.55 * df["bmi"] + 0.05 * df["age"]
                       + 1.8 * smoker + rng.normal(0, 2.0, n)).round(3)
    return df


if __name__ == "__main__":
    from pathlib import Path
    out = Path(__file__).resolve().parent.parent / "data"
    out.mkdir(exist_ok=True)
    for name, maker in [("noise", make_noise), ("signal", make_signal)]:
        df = maker()
        df.to_csv(out / f"{name}.csv", index=False)
        print(name, df.shape, df["outcome_class"].value_counts(normalize=True).round(3).to_dict())
