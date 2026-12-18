"""Step 3: score the model chosen in step 1 on the untouched test split.

Run after all modelling choices are fixed. Only the selected model and the
two baselines are scored.
"""
import json
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import models as m
from data import ROOT, load, split

OUT = ROOT / "results"


def add_groups(df):
    df = df.copy()
    df["Sex"] = df["SEX"].map({1: "male", 2: "female"})
    df["Education"] = df["EDUCATION"].map(
        {1: "graduate school", 2: "university", 3: "high school", 4: "other"})
    df["Age"] = pd.cut(df["AGE"], [0, 29, 39, 49, 120],
                       labels=["21-29", "30-39", "40-49", "50+"]).astype(str)
    df["Credit limit (NT$)"] = pd.cut(
        df["LIMIT_BAL"], [0, 50_000, 140_000, 240_000, np.inf],
        labels=["up to 50k", "50k-140k", "140k-240k", "over 240k"]).astype(str)
    df["September status"] = np.where(df["PAY_0"] >= 1, "late in September",
                                      "not late in September")
    return df


def group_table(df):
    df = add_groups(df)
    parts = []
    for name in ("Sex", "Education", "Age", "Credit limit (NT$)", "September status"):
        for group, g in df.groupby(name):
            both = g["y"].nunique() == 2
            parts.append({"grouping": name, "group": group, "n": len(g),
                          "defaults": int(g["y"].sum()),
                          "observed rate": g["y"].mean(), "mean predicted": g["p"].mean(),
                          "AUC": roc_auc_score(g["y"], g["p"]) if both else np.nan})
    return pd.DataFrame(parts)


def paired_bootstrap(y, p, q, draws=2000, seed=0):
    """95% interval for AUC(p) - AUC(q), resampling clients."""
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(draws):
        i = rng.integers(len(y), size=len(y))
        diffs.append(roc_auc_score(y[i], p[i]) - roc_auc_score(y[i], q[i]))
    return np.percentile(diffs, [2.5, 97.5])


def main():
    warnings.filterwarnings("ignore")
    selected = json.loads((OUT / "selected.json").read_text())
    family = selected["winner"]
    args = selected["best_by_family"][family]["args"]
    dev, test = split(load())

    preds = {name: m.fit_predict(m.baseline(name), dev, test)
             for name in ("base rate", "September status only")}
    preds[family] = m.fit_predict(m.build(family, **args), dev, test)
    table = pd.DataFrame({k: m.scores(test["y"], p) for k, p in preds.items()}).T
    table.to_csv(OUT / "test.csv", float_format="%.4f")
    print(f"development {len(dev)} rows, test {len(test)} rows")
    with pd.option_context("display.width", 250):
        print(table.round(3).to_string())

    y = test["y"].to_numpy()
    low, high = paired_bootstrap(y, preds[family], preds["September status only"])
    gain = roc_auc_score(y, preds[family]) - roc_auc_score(y, preds["September status only"])
    print(f"AUC gain vs September status: {gain:.3f} [{low:.3f}, {high:.3f}]")
    (OUT / "test_gain.json").write_text(json.dumps(
        {"auc_gain_vs_september_status": round(gain, 4),
         "ci95_bootstrap": [round(low, 4), round(high, 4)]}, indent=2) + "\n")

    scored = test.assign(p=preds[family])
    groups = group_table(scored)
    groups.to_csv(OUT / "test_groups.csv", index=False, float_format="%.4f")
    print(groups.round(3).to_string(index=False))

    # Calibration curve: deciles of predicted risk.
    scored["decile"] = pd.qcut(scored["p"], 10, labels=False, duplicates="drop") + 1
    curve = scored.groupby("decile").agg(n=("y", "size"), mean_predicted=("p", "mean"),
                                         observed_rate=("y", "mean"))
    curve.to_csv(OUT / "test_calibration.csv", float_format="%.4f")
    print(curve.round(3).to_string())

    # Failure cases: confident misses in both directions.
    cols = ["LIMIT_BAL", "AGE", "PAY_0", "PAY_2", "BILL_AMT1", "PAY_AMT1", "y", "p"]
    print("Defaulters with the lowest predicted risk\n",
          scored[scored["y"] == 1].nsmallest(5, "p")[cols].round(3).to_string())
    print("Payers with the highest predicted risk\n",
          scored[scored["y"] == 0].nlargest(5, "p")[cols].round(3).to_string())
    missed = scored[(scored["y"] == 1) & (scored["p"] < 0.2)]
    print(f"defaulters with predicted risk < 0.2: {len(missed)} of {int(y.sum())};",
          f"share with PAY_0 <= 0: {(missed['PAY_0'] <= 0).mean():.2f}")


if __name__ == "__main__":
    main()
