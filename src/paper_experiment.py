"""Step 2: do class-imbalance corrections help or harm the predicted risks?

Adapts van den Goorbergh, van Smeden, Timmerman and Van Calster (2022),
https://doi.org/10.1093/jamia/ocac093.

Plan, written before the first run of this script:
- Corrections, applied to training folds only: none, random undersampling,
  random oversampling and SMOTE (5 neighbours), as in the paper.
- Models: logistic regression (the paper's model) and boosting (an extension:
  the paper did not test flexible models). Both keep the step-1 settings.
- Hypothesis 1: no correction raises AUC by more than 0.005 on average.
- Hypothesis 2: every correction makes risks too high, with a calibration
  intercept below -0.5 in all 5 folds, and makes the Brier score worse.
- Also reported: sensitivity and specificity at a 0.5 cut-off, the uncorrected
  model with the cut-off moved to the training default rate, and the corrected
  models after intercept-only recalibration on the training data.
- Change in conditions: remove defaulters from both training and validation
  folds until they are 5% of rows (22% in the data). The paper found the harm
  grows as events become rarer, so we expect more negative intercepts.
- Seeds 0-2 change the resampling, the model and the thinning of training
  folds; validation folds are thinned with seeds 100-102. Scores are averaged.
"""
import json
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

import models as m
from data import ROOT, folds, load, split, thin_positives

OUT = ROOT / "results"
SEEDS = range(3)
RARE_SHARE = 0.05


def run(fold, train, valid, condition, seed, settings):
    warnings.filterwarnings("ignore")
    if condition == "5% defaulters":
        train = thin_positives(train, RARE_SHARE, seed)
        valid = thin_positives(valid, RARE_SHARE, 100 + seed)
    rows = []
    for family in ("Logistic regression", "Boosting"):
        for correction in m.CORRECTIONS:
            model = m.build(family, correction=correction, seed=seed,
                            **settings[family]["args"])
            p = m.fit_predict(model, train, valid)
            base = {"family": family, "condition": condition, "fold": fold,
                    "seed": seed, "train_rate": train["y"].mean()}
            rows.append({**base, "method": correction,
                         **m.scores(valid["y"], p)})
            if correction == "none":
                rows.append({**base, "method": "none, cut-off at training rate",
                             **m.scores(valid["y"], p, threshold=train["y"].mean())})
            else:
                p_train = model.predict_proba(train[m.FEATURES])[:, 1]
                fixed = m.recalibrate(model, train, p_train)(valid)
                rows.append({**base, "method": f"{correction} + recalibration",
                             **m.scores(valid["y"], fixed)})
    return rows


def main():
    settings = json.loads((OUT / "selected.json").read_text())["best_by_family"]
    dev, _ = split(load())
    jobs = [delayed(run)(name, tr, va, cond, seed, settings)
            for name, tr, va in folds(dev)
            for cond in ("all data", "5% defaulters") for seed in SEEDS]
    runs = pd.DataFrame([r for rows in Parallel(n_jobs=-1)(jobs) for r in rows])
    runs.to_csv(OUT / "paper_runs.csv", index=False, float_format="%.5f")

    keys = ["condition", "family", "method"]
    metrics = ["AUC", "cal. intercept", "cal. slope", "Brier", "log loss",
               "mean predicted", "observed rate", "sensitivity", "specificity"]
    by_fold = runs.groupby(keys + ["fold"], sort=False)[metrics].mean()
    summary = by_fold.groupby(keys, sort=False).mean()
    summary.to_csv(OUT / "paper_summary.csv", float_format="%.4f")
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        print(summary.round(3).to_string())

    # Paired differences against no correction, per fold.
    plain = by_fold.xs("none", level="method")
    rows = []
    for (cond, fam, method), g in by_fold.groupby(level=keys, sort=False):
        if method.startswith("none"):
            continue
        diff = g.droplevel(keys) - plain.sort_index().loc[(cond, fam)]
        rows.append({"condition": cond, "family": fam, "method": method,
                     "AUC change, mean": diff["AUC"].mean(),
                     "AUC change, max fold": diff["AUC"].max(),
                     "folds with AUC gain > 0.005": int((diff["AUC"] > 0.005).sum()),
                     "intercept, max fold": g["cal. intercept"].max(),
                     "folds with intercept < -0.5": int((g["cal. intercept"] < -0.5).sum()),
                     "Brier change, mean": diff["Brier"].mean(),
                     "folds with worse Brier": int((diff["Brier"] > 0).sum())})
    checks = pd.DataFrame(rows)
    checks.to_csv(OUT / "paper_checks.csv", index=False, float_format="%.4f")
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        print(checks.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
