"""Diagnostics for proving (or refuting) predictive signal in a dataset.

Method, in order:
1. Distribution checks -- do features follow textbook distributions exactly?
2. One-variable association tests against the target, with effect sizes and
   Holm correction across the whole family of tests.
3. Power analysis -- could a real effect have been missed at this sample size?
4. Models vs a feature-blind baseline under cross-validation, plus a
   permutation test on the best model.
"""
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.power import GofChisquarePower

TARGET = "outcome_class"
CLASSES = ["A", "B", "C", "D"]
CONTINUOUS = ["age", "bmi", "glucose", "protein_ratio", "lab_value"]
COUNTS = ["medication_count", "days_hospitalized"]
CATEGORICAL = {
    "sex": ["Female", "Male"], "smoker": ["No", "Yes"], "readmitted": [0, 1],
    "urban": [0, 1], "clinic_code": ["C1", "C2", "C3", "C4", "C5"],
    "exercise_frequency": ["None", "Low", "Moderate", "High"],
    "diet_quality": ["Poor", "Average", "Good"],
    "income_bracket": ["Low", "Middle", "High"],
    "education_level": ["None", "Primary", "Secondary", "Tertiary"],
}
FEATURES = CONTINUOUS[:-1] + COUNTS + list(CATEGORICAL)  # lab_value is the 2nd target


def cramers_v(x: pd.Series, y: pd.Series) -> float:
    table = pd.crosstab(x, y)
    chi2 = stats.chi2_contingency(table, correction=False)[0]
    return float(np.sqrt(chi2 / (table.values.sum() * (min(table.shape) - 1))))


def epsilon_squared(h: float, n: int) -> float:
    return h / (n - 1)


def distribution_checks(df: pd.DataFrame) -> dict:
    out = {}
    chi2, p = stats.chisquare(df["age"].value_counts().sort_index())
    out["age_uniform_chi2_p"] = float(p)
    x = df["protein_ratio"]
    out["protein_ratio_uniform_ks_p"] = float(
        stats.kstest(x, "uniform", args=(x.min(), x.max() - x.min())).pvalue)
    for col in COUNTS:
        v, lam, n = df[col], df[col].mean(), len(df)
        cap = int(stats.poisson.ppf(1 - 5 / n, lam))
        observed = v.clip(upper=cap).value_counts().reindex(range(cap + 1), fill_value=0)
        expected = n * np.append(stats.poisson.pmf(range(cap), lam),
                                 stats.poisson.sf(cap - 1, lam))
        out[f"{col}_poisson_gof_p"] = float(stats.chisquare(observed, expected, ddof=1).pvalue)
        out[f"{col}_var_over_mean"] = float(v.var() / lam)
    slope, intercept = np.polyfit(df["bmi"], df["lab_value"], 1)
    out["lab_on_bmi"] = {"slope": float(slope), "intercept": float(intercept),
                         "r2": float(np.corrcoef(df["bmi"], df["lab_value"])[0, 1] ** 2),
                         "residual_sd": float((df["lab_value"] - df["bmi"]).std())}
    return out


def association_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in CONTINUOUS[:-1] + COUNTS:
        h, p = stats.kruskal(*[df.loc[df[TARGET] == g, col] for g in CLASSES])
        rows.append((col, "Kruskal-Wallis", h, len(CLASSES) - 1, p,
                     "epsilon2", epsilon_squared(h, len(df))))
    for col, bounds in {"medication_count": (0, 8), "days_hospitalized": (1, 11)}.items():
        x = df[col].clip(*bounds)
        chi2, p, dof, _ = stats.chi2_contingency(pd.crosstab(x, df[TARGET]))
        rows.append((col, "chi-square (shape)", chi2, dof, p,
                     "Cramer V", cramers_v(x, df[TARGET])))
    for col in CATEGORICAL:
        chi2, p, dof, _ = stats.chi2_contingency(pd.crosstab(df[col], df[TARGET]))
        rows.append((col, "chi-square", chi2, dof, p, "Cramer V", cramers_v(df[col], df[TARGET])))
    assoc = pd.DataFrame(rows, columns=["feature", "test", "stat", "dof", "p", "effect", "size"])
    assoc["p_holm"] = multipletests(assoc["p"], method="holm")[1]
    return assoc.sort_values("p").reset_index(drop=True)


def power_table(df: pd.DataFrame, assoc: pd.DataFrame) -> pd.DataFrame:
    alpha, power, n = 0.05 / len(assoc), GofChisquarePower(), len(df)
    out = assoc.copy()
    out["w"] = np.sqrt(out["stat"] / n)                 # Cohen's w, observed
    out["w_noise"] = np.sqrt(out["dof"] / n)            # w expected under pure noise
    out["w_min_80pct"] = [power.solve_power(nobs=n, alpha=alpha, power=0.8, n_bins=d + 1)
                          for d in out["dof"]]
    out["power_small_w0.1"] = [power.power(effect_size=0.1, nobs=n, alpha=alpha, n_bins=d + 1)
                               for d in out["dof"]]
    return out


def model_comparison(df: pd.DataFrame, n_permutations: int = 100) -> dict:
    from sklearn.compose import make_column_transformer
    from sklearn.dummy import DummyClassifier
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_validate, permutation_test_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    X, y = df[FEATURES], df[TARGET]
    encode = make_column_transformer(
        (OneHotEncoder(handle_unknown="ignore"), list(CATEGORICAL)),
        (StandardScaler(), CONTINUOUS[:-1] + COUNTS))
    models = {
        "baseline (class shares)": DummyClassifier(strategy="prior"),
        "logistic regression": make_pipeline(encode, LogisticRegression(max_iter=1000)),
        "gradient boosting": make_pipeline(encode, HistGradientBoostingClassifier(random_state=0)),
    }
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    scores = {}
    for name, model in models.items():
        s = cross_validate(model, X, y, cv=cv,
                           scoring=["neg_log_loss", "balanced_accuracy", "f1_macro"])
        scores[name] = {k[5:]: float(v.mean()) for k, v in s.items() if k.startswith("test_")}
        scores[name]["log_loss"] = -scores[name].pop("neg_log_loss")
    score, perm, p = permutation_test_score(
        models["logistic regression"], X, y, cv=cv, scoring="neg_log_loss",
        n_permutations=n_permutations, random_state=0)
    return {"cv_scores": scores,
            "permutation": {"log_loss": float(-score),
                            "shuffled_log_loss_mean": float(-perm.mean()), "p": float(p)}}
