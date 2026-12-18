"""Models, class-imbalance corrections and metrics. All fitting uses training rows only."""
import numpy as np
from imblearn.over_sampling import SMOTE, RandomOverSampler
from imblearn.pipeline import Pipeline
from imblearn.under_sampling import RandomUnderSampler
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             log_loss, roc_auc_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from data import AMOUNTS, CATEGORICAL, FEATURES, signed_log


def inputs(features, scale=True, log_amounts=True):
    """One-hot categories; money amounts log-transformed; numbers standardised."""
    cats = [f for f in features if f in CATEGORICAL]
    amounts = [f for f in features if f in AMOUNTS]
    other = [f for f in features if f not in cats + amounts]
    amount_steps = [FunctionTransformer(signed_log)] if log_amounts else []
    if scale:
        amount_steps.append(StandardScaler())
    return ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cats),
        ("amounts", make_pipeline(*amount_steps) if amount_steps else "passthrough", amounts),
        ("other", StandardScaler() if scale else "passthrough", other),
    ])


def _estimator(family, seed, **settings):
    if family == "Logistic regression":
        return LogisticRegression(C=settings.get("C", 1.0), max_iter=2000,
                                  class_weight=settings.get("class_weight"))
    if family == "Boosting":
        return HistGradientBoostingClassifier(
            learning_rate=settings.get("learning_rate", 0.05), max_iter=200,
            max_leaf_nodes=settings.get("max_leaf_nodes", 15),
            min_samples_leaf=settings.get("min_samples_leaf", 100),
            l2_regularization=1.0, early_stopping=False, random_state=seed,
            class_weight=settings.get("class_weight"))
    if family == "Random forest":
        return RandomForestClassifier(
            n_estimators=300, min_samples_leaf=settings.get("min_samples_leaf", 20),
            max_features="sqrt", n_jobs=1, random_state=seed,
            class_weight=settings.get("class_weight"))
    raise ValueError(family)


CORRECTIONS = {
    "none": None,
    "undersampling": lambda seed: RandomUnderSampler(random_state=seed),
    "oversampling": lambda seed: RandomOverSampler(random_state=seed),
    "SMOTE": lambda seed: SMOTE(k_neighbors=5, random_state=seed),
}


def build(family, features=FEATURES, correction="none", seed=0, **settings):
    """Preprocessing, an optional resampling step (training data only), model."""
    # Trees ignore monotone rescaling, so every family gets the same inputs.
    # This also gives SMOTE comparable distances between columns.
    log_amounts = settings.pop("log_amounts", True)
    steps = [("inputs", inputs(features, log_amounts=log_amounts))]
    if CORRECTIONS[correction] is not None:
        steps.append(("resample", CORRECTIONS[correction](seed)))
    steps.append(("model", _estimator(family, seed, **settings)))
    return Pipeline(steps)


def baseline(name):
    """Two simple references: the training default rate for everyone, and a
    logistic regression on September's repayment status alone."""
    if name == "base rate":
        return make_pipeline(inputs(["AGE"]), DummyClassifier(strategy="prior"))
    if name == "September status only":
        return make_pipeline(inputs(["PAY_0"]), LogisticRegression())
    raise ValueError(name)


def recalibrate(model, train, p_train, features=FEATURES):
    """Shift log-odds so the mean prediction on the original training rows
    matches their default rate (the paper's intercept-only recalibration)."""
    shift, _ = calibration(train["y"].to_numpy(), p_train)

    def predict(df):
        p = np.clip(model.predict_proba(df[features])[:, 1], 1e-6, 1 - 1e-6)
        return 1 / (1 + np.exp(-(np.log(p / (1 - p)) + shift)))
    return predict


def fit_predict(model, train, valid, features=FEATURES):
    model.fit(train[features], train["y"])
    return model.predict_proba(valid[features])[:, 1]


def calibration(y, p):
    """Calibration intercept (with slope fixed at 1) and calibration slope.

    Intercept < 0: predicted probabilities are too high on average.
    Slope < 1: predictions are too extreme.
    """
    p = np.clip(p, 1e-6, 1 - 1e-6)
    lp = np.log(p / (1 - p))
    if np.ptp(lp) == 0:
        slope = np.nan  # a constant prediction has no slope
    else:
        # Slope: logistic regression of y on the log-odds, effectively unpenalised.
        slope = LogisticRegression(C=1e6, max_iter=1000).fit(lp[:, None], y).coef_[0, 0]
    # Intercept: Newton steps for a in logit(P(y)) = a + lp.
    a = 0.0
    for _ in range(50):
        q = 1 / (1 + np.exp(-(a + lp)))
        step = (y - q).sum() / max((q * (1 - q)).sum(), 1e-12)
        a += step
        if abs(step) < 1e-10:
            break
    return a, slope


def top_share_rate(y, p, share=0.1):
    """Default rate among the `share` of clients with the highest scores.

    Clients tied at the cut-off count with equal fractional weight, so the
    result does not depend on row order.
    """
    y, p = np.asarray(y, dtype=float), np.asarray(p)
    n = share * len(y)
    cut = np.sort(p)[::-1][int(np.ceil(n)) - 1]
    above, tied = p > cut, p == cut
    weight = (n - above.sum()) / tied.sum()
    return (y[above].sum() + weight * y[tied].sum()) / n


def scores(y, p, threshold=0.5):
    y = np.asarray(y)
    a, b = calibration(y, p)
    pred = p >= threshold
    return {"AUC": roc_auc_score(y, p), "AP": average_precision_score(y, p),
            "log loss": log_loss(y, np.clip(p, 1e-6, 1 - 1e-6)),
            "Brier": brier_score_loss(y, p), "cal. intercept": a, "cal. slope": b,
            "mean predicted": p.mean(), "observed rate": y.mean(),
            "top 10% rate": top_share_rate(y, p),
            "sensitivity": pred[y == 1].mean(), "specificity": (~pred[y == 0]).mean()}
