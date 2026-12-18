"""Download the credit-card default data and define the splits.

Task: from a client's profile and the last six monthly statements
(April-September 2005), estimate the probability of default next month.
"""
import hashlib
import io
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

ROOT = Path(__file__).resolve().parents[1]
XLS = ROOT / "data" / "raw" / "default of credit card clients.xls"
URL = "https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip"
SHA256 = "30c6be3abd8dcfd3e6096c828bad8c2f011238620f5369220bd60cfc82700933"

MONTHS = ["Sep", "Aug", "Jul", "Jun", "May", "Apr"]  # 1 = September 2005
STATUS = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
BILLS = [f"BILL_AMT{i}" for i in range(1, 7)]
PAID = [f"PAY_AMT{i}" for i in range(1, 7)]
AMOUNTS = ["LIMIT_BAL"] + BILLS + PAID
CATEGORICAL = ["EDUCATION", "MARRIAGE"]
FEATURES = CATEGORICAL + ["AGE"] + STATUS + AMOUNTS
# SEX is kept for the error analysis only: lenders should not score on it.
GROUP_ONLY = ["SEX"]

SEED = 2026
TEST_SHARE = 0.2
FOLDS = 5


def download():
    if not XLS.exists():
        XLS.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(URL, timeout=90) as response:
            archive = zipfile.ZipFile(io.BytesIO(response.read()))
        XLS.write_bytes(archive.read(XLS.name))
    digest = hashlib.sha256(XLS.read_bytes()).hexdigest()
    if digest != SHA256:
        raise ValueError(f"{XLS} has an unexpected checksum: {digest}")


def load():
    download()
    df = pd.read_excel(XLS, header=1, engine="xlrd")
    df = df.rename(columns={"default payment next month": "y"}).drop(columns="ID")
    # Codes the data description does not define go to "other".
    df["EDUCATION"] = df["EDUCATION"].replace({0: 4, 5: 4, 6: 4})
    df["MARRIAGE"] = df["MARRIAGE"].replace({0: 3})
    return df


def split(df):
    """Stratified 80/20 split. Each row is a different client at one date."""
    dev, test = train_test_split(df, test_size=TEST_SHARE, stratify=df["y"],
                                 random_state=SEED)
    return dev.sort_index(), test.sort_index()


def folds(dev):
    """Yield (name, train, validation) for 5 stratified folds of the development set."""
    cv = StratifiedKFold(FOLDS, shuffle=True, random_state=SEED)
    for i, (tr, va) in enumerate(cv.split(dev, dev["y"]), start=1):
        yield f"Fold {i}", dev.iloc[tr], dev.iloc[va]


def thin_positives(df, share, seed):
    """Drop random defaulters until they are `share` of the rows."""
    pos, neg = df[df["y"] == 1], df[df["y"] == 0]
    keep = round(share * len(neg) / (1 - share))
    return pd.concat([neg, pos.sample(n=keep, random_state=seed)]).sort_index()


def signed_log(x):
    """log(1 + |x|) with the sign kept: bills can be negative (overpayment)."""
    return np.sign(x) * np.log1p(np.abs(x))
