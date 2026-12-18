"""Step 1: compare baselines, model families and settings with 5-fold CV.

Never reads the test split. Writes results/validation*.csv and selected.json.
"""
import json
import warnings

import pandas as pd
from joblib import Parallel, delayed

import models as m
from data import FEATURES, ROOT, STATUS, folds, load, split

OUT = ROOT / "results"
NO_STATUS = [f for f in FEATURES if f not in STATUS]

# (family, setting label, arguments). Each family has a reference setting
# (marked) and variants that change one choice.
CANDIDATES = [
    ("Logistic regression", "C=1, log amounts (reference)", {"C": 1.0}),
    ("Logistic regression", "C=0.01", {"C": 0.01}),
    ("Logistic regression", "C=0.1", {"C": 0.1}),
    ("Logistic regression", "raw amounts", {"C": 1.0, "log_amounts": False}),
    ("Boosting", "15 leaves, lr 0.05 (reference)", {}),
    ("Boosting", "lr 0.02", {"learning_rate": 0.02}),
    ("Boosting", "lr 0.1", {"learning_rate": 0.1}),
    ("Boosting", "7 leaves", {"max_leaf_nodes": 7}),
    ("Boosting", "31 leaves", {"max_leaf_nodes": 31}),
    ("Boosting", "no repayment status", {"features": NO_STATUS}),
    ("Random forest", "leaf 20 (reference)", {}),
    ("Random forest", "leaf 5", {"min_samples_leaf": 5}),
    ("Random forest", "leaf 50", {"min_samples_leaf": 50}),
]
BASELINES = ["base rate", "September status only"]


def run(window, train, valid, family, setting, args):
    warnings.filterwarnings("ignore")
    if family == "Baseline":
        model, features = m.baseline(setting), FEATURES
    else:
        args = dict(args)
        features = args.pop("features", FEATURES)
        model = m.build(family, features=features, **args)
    p = m.fit_predict(model, train, valid, features)
    return {"family": family, "setting": setting, "window": window,
            "n_train": len(train), "n_valid": len(valid), **m.scores(valid["y"], p)}


def main():
    OUT.mkdir(exist_ok=True)
    dev, _ = split(load())
    cv = list(folds(dev))
    specs = [("Baseline", b, {}) for b in BASELINES] + CANDIDATES
    runs = pd.DataFrame(Parallel(n_jobs=-1)(
        delayed(run)(name, tr, va, f, s, a) for name, tr, va in cv for f, s, a in specs))
    runs.to_csv(OUT / "validation_runs.csv", index=False, float_format="%.4f")

    names = [f[0] for f in cv]
    table = runs.pivot_table(index=["family", "setting"], columns="window",
                             values="AUC", sort=False)[names]
    table.insert(0, "mean AUC", table.mean(axis=1))
    table.insert(1, "SD", table.iloc[:, 1:].std(axis=1))
    for metric in ("log loss", "Brier", "top 10% rate", "cal. intercept"):
        table[f"mean {metric}"] = runs.groupby(["family", "setting"], sort=False)[metric].mean()
    table = table.sort_values("mean AUC", ascending=False)
    table.to_csv(OUT / "validation.csv", float_format="%.4f")
    with pd.option_context("display.width", 250):
        print(table.round(3).to_string())

    best = {}
    for family in ("Logistic regression", "Boosting", "Random forest"):
        setting = table.loc[family]["mean AUC"].idxmax()
        args = next(a for f, s, a in CANDIDATES if (f, s) == (family, setting))
        best[family] = {"setting": setting, "args": args,
                        "mean_AUC": round(float(table.loc[(family, setting), "mean AUC"]), 4)}
    winner = max(best, key=lambda f: best[f]["mean_AUC"])
    (OUT / "selected.json").write_text(json.dumps(
        {"winner": winner, "best_by_family": best}, indent=2, default=list) + "\n")
    print("Selected:", winner, best[winner])


if __name__ == "__main__":
    main()
