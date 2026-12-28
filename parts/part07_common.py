"""Shared by the Part 7 scripts: the labelled months and the two preprocessors."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, SplineTransformer, StandardScaler

from taxi.data import splits
from taxi.features import CAT, NUM, ZonePairHistory, is_late

ROUTE = ["pair_median_min", "pair_median_miles", "pu_median_min", "do_median_min"]


def labelled():
    """train, validation, test with route history (fitted on train only) and the label `late`."""
    tr, va, te = splits()
    hist = ZonePairHistory().fit(tr)
    out = []
    for d in (tr, va, te):
        d = hist.transform(d)
        d["late"] = is_late(d)
        routes = pd.MultiIndex.from_frame(d[["PULocationID", "DOLocationID"]])
        d["route_known"] = routes.isin(hist.pair_.index).astype(int)  # 5+ training trips
        d["hour_of_week"] = d["dow"] * 24 + d["hour"]
        out.append(d)
    return out


def tree_columns(extra=("route_known",)):
    """Trees: numbers as they are, categories as integer codes, missing values left alone."""
    codes = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1, encoded_missing_value=-1)
    return ColumnTransformer([("num", "passthrough", NUM + list(extra)), ("cat", codes, CAT)])


def plain_columns(extra=("route_known",)):
    """Every number enters as one straight line; categories other than zones one-hot."""
    num = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler())
    cat = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=200)
    return ColumnTransformer(
        [("num", num, NUM + list(extra)), ("cat", cat, ["pu_borough", "do_borough", "VendorID"])]
    )


def shaped_columns(extra=("route_known",)):
    """The same facts, shaped for a linear model: splines, hour-of-week and zones one-hot."""
    curve = make_pipeline(SplineTransformer(n_knots=6, degree=3, knots="quantile"), StandardScaler())
    pax = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler())
    onehot = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=200)
    return ColumnTransformer(
        [
            ("route", curve, ROUTE),
            ("pax", pax, ["passenger_count"]),
            ("cat", onehot, CAT + ["hour_of_week"]),
            ("extra", "passthrough", list(extra)),
        ]
    )


def ece(y, p, bins=10):
    """Expected calibration error over equal-count bins."""
    y, p = np.asarray(y), np.asarray(p)
    parts = np.array_split(np.argsort(p, kind="stable"), bins)
    return float(sum(len(i) * abs(y[i].mean() - p[i].mean()) for i in parts) / len(y))
