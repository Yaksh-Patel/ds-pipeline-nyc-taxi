"""Features fitted on training data only. Used from Part 6 onwards."""

from __future__ import annotations

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

NUM = [
    "hour",
    "dow",
    "is_weekend",
    "is_night",
    "passenger_count",
    "pair_median_min",
    "pair_median_miles",
    "pu_median_min",
    "do_median_min",
]
CAT = ["PULocationID", "DOLocationID", "pu_borough", "do_borough", "VendorID"]
LATE_BY = 10  # minutes over the route's usual time


class ZonePairHistory(BaseEstimator, TransformerMixin):
    """Typical duration and distance of a route, learned from training trips.

    trip_distance itself is not known at pickup; how far this pair of zones
    usually is, is. Rare pairs fall back to the pickup zone, then to the overall median.
    """

    def __init__(self, min_trips: int = 5):
        self.min_trips = min_trips

    def fit(self, X: pd.DataFrame, y=None):
        g = X.groupby(["PULocationID", "DOLocationID"]).agg(
            pair_median_min=("duration_min", "median"),
            pair_median_miles=("trip_distance", "median"),
            n=("duration_min", "size"),
        )
        self.pair_ = g[g["n"] >= self.min_trips].drop(columns="n")
        self.pu_ = X.groupby("PULocationID").agg(
            pu_median_min=("duration_min", "median"), _pu_miles=("trip_distance", "median")
        )
        self.do_ = X.groupby("DOLocationID").agg(do_median_min=("duration_min", "median"))
        self.min_, self.miles_ = X["duration_min"].median(), X["trip_distance"].median()
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        o = X.join(self.pair_, on=["PULocationID", "DOLocationID"]).join(self.pu_, on="PULocationID")
        o = o.join(self.do_, on="DOLocationID")
        o["pu_median_min"] = o["pu_median_min"].fillna(self.min_)
        o["do_median_min"] = o["do_median_min"].fillna(self.min_)
        o["pair_median_min"] = o["pair_median_min"].fillna(o["pu_median_min"])
        o["pair_median_miles"] = o["pair_median_miles"].fillna(o["_pu_miles"]).fillna(self.miles_)
        return o.drop(columns="_pu_miles")


def is_late(d: pd.DataFrame) -> pd.Series:
    """Classification target. `d` must already have been through ZonePairHistory.transform."""
    return (d["duration_min"] > d["pair_median_min"] + LATE_BY).astype(int)
