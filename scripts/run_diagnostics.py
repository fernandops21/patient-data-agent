"""Generate both synthetic datasets, run every diagnostic, save figures + results."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from generate_data import make_noise, make_signal
from diagnostics import (CATEGORICAL, CLASSES, CONTINUOUS, COUNTS, TARGET,
                         association_table, distribution_checks,
                         model_comparison, power_table)

ROOT = Path(__file__).resolve().parent.parent
sns.set_theme(style="whitegrid", rc={"axes.grid.axis": "y"})
results = {}

for name, maker in [("noise", make_noise), ("signal", make_signal)]:
    df = maker()
    df.to_csv(ROOT / "data" / f"{name}.csv", index=False)
    assoc = power_table(df, association_table(df))
    assoc.to_csv(ROOT / "results" / f"associations_{name}.csv", index=False)
    results[name] = {
        "class_shares": df[TARGET].value_counts(normalize=True).round(4).to_dict(),
        "distribution_checks": distribution_checks(df),
        "smallest_holm_p": float(assoc["p_holm"].min()),
        "significant_after_holm": assoc.loc[assoc["p_holm"] < 0.05, "feature"].tolist(),
        "max_effect_size": float(assoc["size"].max()),
        "min_power_small_effect": float(assoc["power_small_w0.1"].min()),
        "models": model_comparison(df, n_permutations=100),
    }
    print(name, "holm-significant:", results[name]["significant_after_holm"],
          "| smallest Holm p:", round(results[name]["smallest_holm_p"], 4))

    # Figure 1: continuous distributions
    fig, axes = plt.subplots(2, 3, figsize=(14, 7), tight_layout=True)
    for ax, col in zip(axes.flat, CONTINUOUS):
        sns.histplot(df, x=col, bins=30, ax=ax)
    axes.flat[-1].remove(); fig.suptitle(f"{name}: continuous variables")
    fig.savefig(ROOT / "figures" / f"distributions_{name}.svg"); plt.close(fig)

    # Figure 2: box + ECDF by outcome class (age, bmi)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), tight_layout=True)
    for row, col in enumerate(["age", "bmi"]):
        sns.boxplot(df, x=TARGET, y=col, order=CLASSES, ax=axes[row][0])
        sns.ecdfplot(df, x=col, hue=TARGET, hue_order=CLASSES, ax=axes[row][1])
    fig.suptitle(f"{name}: age and bmi by outcome class")
    fig.savefig(ROOT / "figures" / f"by_class_{name}.svg"); plt.close(fig)

    # Figure 3: lab_value vs bmi (the leakage check)
    fig, ax = plt.subplots(figsize=(7, 5), tight_layout=True)
    sns.scatterplot(df.sample(2000, random_state=0), x="bmi", y="lab_value", s=6, ax=ax)
    ax.set_title(f"{name}: lab_value vs bmi")
    fig.savefig(ROOT / "figures" / f"lab_vs_bmi_{name}.svg"); plt.close(fig)

    # Figure 4: observed effect (Cohen w) vs the noise floor
    plot = assoc.sort_values("w")
    fig, ax = plt.subplots(figsize=(9, 6), tight_layout=True)
    ax.barh(plot["feature"] + " (" + plot["test"] + ")", plot["w"], label="observed w")
    ax.scatter(plot["w_noise"], range(len(plot)), color="black", marker="|", s=220,
               label="w expected under pure noise")
    ax.axvline(0.1, color="red", linestyle="--", label="small effect (w = 0.1)")
    ax.set_xlabel("Cohen's w"); ax.legend(); ax.set_title(f"{name}: effect sizes vs noise floor")
    fig.savefig(ROOT / "figures" / f"effect_sizes_{name}.svg"); plt.close(fig)

# Figure 5: model log loss, noise vs signal
rows = [{"dataset": d, "model": m, "log_loss": s["log_loss"]}
        for d in results for m, s in results[d]["models"]["cv_scores"].items()]
fig, ax = plt.subplots(figsize=(9, 5), tight_layout=True)
sns.barplot(pd.DataFrame(rows), x="model", y="log_loss", hue="dataset", ax=ax)
ax.set_title("5-fold CV log loss (lower is better): models vs class-share baseline")
plt.setp(ax.get_xticklabels(), rotation=15, ha="right")
fig.savefig(ROOT / "figures" / "model_logloss.svg"); plt.close(fig)

(ROOT / "results" / "results.json").write_text(json.dumps(results, indent=2))
print(json.dumps(results, indent=2)[:4000])
