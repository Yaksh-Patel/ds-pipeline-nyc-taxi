"""Part 8b: find odd trips with six detectors, and score them on errors planted on purpose.

python parts/part08_trips.py      # about a minute; writes results/part08.json ("trips")

A finished trip is being checked here, not predicted, so distance, fare and duration are all legal.
"""

import json
import time

import numpy as np
import pandas as pd
from sklearn.covariance import EmpiricalCovariance, MinCovDet
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score
from sklearn.neighbors import LocalOutlierFactor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import RobustScaler
from sklearn.svm import OneClassSVM

from taxi.data import SEED, save_result, splits
from taxi.features import ZonePairHistory

COLS = ["log_miles", "log_min", "log_fare", "miles_vs_route", "min_vs_route"]
RATIOS = ["miles_vs_route", "min_vs_route", "speed", "fare_per_mile", "fare_per_min"]


def trip_features(d: pd.DataFrame, route: ZonePairHistory) -> pd.DataFrame:
    """Logs turn 'ten times too big' into a fixed step; route columns say what was normal here."""
    d = route.transform(d)
    f = pd.DataFrame(index=d.index)
    f["log_miles"] = np.log(d.trip_distance.clip(lower=0.01))
    f["log_min"] = np.log(d.duration_min)
    f["log_fare"] = np.log(d.fare_amount.clip(lower=0.01))
    f["miles_vs_route"] = f.log_miles - np.log(d.pair_median_miles.clip(lower=0.1))
    f["min_vs_route"] = f.log_min - np.log(d.pair_median_min)
    f["speed"] = f.log_miles - f.log_min
    f["fare_per_mile"] = f.log_fare - f.log_miles
    f["fare_per_min"] = f.log_fare - f.log_min
    return f


def plant(d: pd.DataFrame, per_kind: int = 125) -> tuple[pd.DataFrame, pd.Series]:
    """Corrupt a few hundred trips in four known ways, so there is something to score against."""
    d = d.copy()
    rng = np.random.default_rng(SEED)
    rows = rng.choice(d.index, 4 * per_kind, replace=False).reshape(4, per_kind)
    kind = pd.Series("", index=d.index)
    d.loc[rows[0], "trip_distance"] *= 10  # a slipped decimal point
    d.loc[rows[1], "trip_distance"] *= 0.1
    d.loc[rows[2], "fare_amount"] *= 10
    d.loc[rows[3], "duration_min"] = (d.loc[rows[3], "duration_min"] + 90).clip(upper=180)  # meter left on
    for r, n in zip(rows, ["miles x10", "miles / 10", "fare x10", "meter left on"]):
        kind[r] = n
    return d, kind


class RobustZ:
    """Largest single-column distance from the median, in MAD units."""

    def fit(self, X):
        self.med = np.median(X, axis=0)
        self.mad = 1.4826 * np.median(np.abs(X - self.med), axis=0)
        return self

    def score(self, X):
        return np.abs((X - self.med) / self.mad).max(axis=1)


class Reconstruction:
    """Squeeze through two numbers, rebuild, and call the error the score."""

    def __init__(self, model):
        self.model = model

    def fit(self, X):
        if isinstance(self.model, PCA):
            self.model.fit(X)
        else:
            self.model.fit(X, X)
        return self

    def score(self, X):
        if isinstance(self.model, PCA):
            back = self.model.inverse_transform(self.model.transform(X))
        else:
            back = self.model.predict(X)
        return ((X - back) ** 2).sum(axis=1)


def detectors():
    """name -> (estimator, rows to fit on, how to read 'bigger = odder' off it)."""
    return {
        "robust z": (RobustZ(), 300_000, lambda m, X: m.score(X)),
        "Mahalanobis": (EmpiricalCovariance(), 300_000, lambda m, X: m.mahalanobis(X)),
        "Mahalanobis, robust (MCD)": (MinCovDet(random_state=SEED), 20_000, lambda m, X: m.mahalanobis(X)),
        "Isolation Forest": (
            IsolationForest(n_estimators=300, max_samples=256, random_state=SEED, n_jobs=2),
            300_000,
            lambda m, X: -m.score_samples(X),
        ),
        "LOF": (
            LocalOutlierFactor(n_neighbors=50, novelty=True, n_jobs=2),
            30_000,
            lambda m, X: -m.score_samples(X),
        ),
        "one-class SVM": (OneClassSVM(nu=0.01, gamma="scale"), 10_000, lambda m, X: -m.score_samples(X)),
        "PCA reconstruction": (Reconstruction(PCA(2)), 300_000, lambda m, X: m.score(X)),
        "autoencoder": (
            Reconstruction(
                MLPRegressor(
                    hidden_layer_sizes=(16, 2, 16),
                    activation="tanh",
                    early_stopping=True,
                    tol=1e-3,
                    random_state=SEED,
                )
            ),
            30_000,
            lambda m, X: m.score(X),
        ),
    }


def why(d: pd.DataFrame) -> pd.Series:
    """Plain rules, written after looking, that say what a flagged trip looks like."""
    mph = d.trip_distance / (d.duration_min / 60)
    out = pd.Series("no obvious reason", index=d.index)
    out[d.fare_amount < 3] = "fare below the USD 3 meter start"
    out[d.duration_min > 3 * d.pair_median_min] = "far slower than the route"
    out[d.trip_distance > 3 * d.pair_median_miles] = "far longer than the route"
    out[d.trip_distance < 0.33 * d.pair_median_miles] = "distance too short for the route"
    out[(d.fare_amount >= 50) & (d.trip_distance < 2)] = "big fare, almost no distance"
    out[
        (d.trip_distance > 2)
        & (d.fare_amount > 12 * d.trip_distance)
        & (d.fare_amount > 2.5 * d.duration_min)
    ] = "fare far above miles and minutes"
    out[(d.trip_distance > 2) & (d.fare_amount < 3)] = "fare below the USD 3 meter start"
    out[mph > 65] = "average speed over 65 mph"
    return out


def main():
    train, april, _ = splits()
    route = ZonePairHistory().fit(train)
    dirty, kind = plant(april)
    frames = [trip_features(d, route) for d in (train, dirty, april)]
    views = {}
    for view, cols in {"plain": COLS, "ratios": RATIOS}.items():
        scale = RobustScaler().fit(frames[0][cols])
        views[view] = [scale.transform(f[cols]) for f in frames]
    odd = why(route.transform(dirty)) != "no obvious reason"
    y = (kind != "").astype(int)
    rng = np.random.default_rng(SEED)
    r = {
        "planted": int(y.sum()),
        "rows": len(april),
        "by_detector": {},
        "corr_miles_fare": float(frames[0].log_miles.corr(frames[0].log_fare)),
    }
    clean = {}
    runs = [(n, "plain", d) for n, d in detectors().items()]
    runs.append(("Isolation Forest, ratio columns", "ratios", detectors()["Isolation Forest"]))
    for name, view, (m, n, read) in runs:
        X, P, A = views[view]
        fit_on = X if n >= len(X) else X[rng.choice(len(X), n, replace=False)]
        t0 = time.perf_counter()
        m.fit(fit_on)
        t1 = time.perf_counter()
        s = np.asarray(read(m, P))
        t2 = time.perf_counter()
        clean[name] = np.asarray(read(m, A))
        top = np.argsort(-s)
        r["by_detector"][name] = {
            "fit_rows": len(fit_on),
            "fit_s": t1 - t0,
            "score_s": t2 - t1,
            "average_precision": average_precision_score(y, s),
            "precision_at_100": y.iloc[top[:100]].mean(),
            "precision_at_500": y.iloc[top[:500]].mean(),
            "planted_or_explained_at_500": (odd | (y == 1)).iloc[top[:500]].mean(),
            "recall_at_1000": y.iloc[top[:1000]].sum() / y.sum(),
            "found_in_1000_by_kind": kind.iloc[top[:1000]]
            .value_counts()
            .drop("", errors="ignore")
            .div(125)
            .to_dict(),
        }
    # what turns up when nothing is planted
    full = route.transform(april)
    full["why"] = why(full)
    full["mph"] = full.trip_distance / (full.duration_min / 60)
    r["reasons_all_trips"] = full.why.value_counts(normalize=True).to_dict()
    r["top200_reasons"] = {
        n: full.why.iloc[np.argsort(-s)[:200]].value_counts().to_dict() for n, s in clean.items()
    }
    tops = {n: set(np.argsort(-s)[:200]) for n, s in clean.items()}
    r["overlap_top200_with_iforest"] = {n: len(tops[n] & tops["Isolation Forest"]) / 200 for n in tops}
    votes = pd.Series([i for t in tops.values() for i in t]).value_counts()
    r["in_all"] = int((votes == len(tops)).sum())
    r["in_only_1"] = int((votes == 1).sum())
    r["in_any"] = len(votes)
    cols = [
        "duration_min",
        "trip_distance",
        "fare_amount",
        "mph",
        "pair_median_min",
        "pair_median_miles",
        "pu_zone",
        "RatecodeID",
        "why",
    ]
    r["examples"] = full.iloc[np.argsort(-clean["Isolation Forest"])[:12]][cols].to_dict("records")
    low = april.fare_amount < 3
    r["fare_below_3"] = {
        "april_rows": int(low.sum()),
        "payment_type_0": float((april.payment_type[low] == 0).mean()),
        "median_miles": float(april.trip_distance[low].median()),
        "median_fare": float(april.fare_amount[low].median()),
        "share_of_type_0_trips": float(low[april.payment_type == 0].mean()),
    }
    # a thin sample for the sketch: natural trips plus what each view catches
    idx = rng.choice(len(april), 450, replace=False)
    r["sketch_points"] = np.c_[april.trip_distance.iloc[idx], april.duration_min.iloc[idx]].round(2).tolist()
    L = np.log(np.c_[train.trip_distance.clip(lower=0.01), train.duration_min])
    r["sketch_mean"], r["sketch_cov"] = L.mean(0).tolist(), np.cov(L.T).tolist()
    Z = (np.log(np.c_[april.trip_distance.clip(lower=0.01), april.duration_min]) - L.mean(0)) / L.std(0)
    c = np.corrcoef(L.T)[0, 1]
    dist = np.sqrt((Z[:, 0] ** 2 - 2 * c * Z[:, 0] * Z[:, 1] + Z[:, 1] ** 2) / (1 - c**2))
    inside = (np.abs(Z) < 2.5).all(axis=1)
    r["inside_box_outside_ellipse"] = int((inside & (dist > 3.41)).sum())  # 3.41: 99.7% of a 2-D Gaussian
    i = int(np.argmax(np.where(inside, dist, 0)))
    r["sketch_trip"] = {
        "miles": april.trip_distance[i],
        "minutes": april.duration_min[i],
        "route_miles": full.pair_median_miles[i],
        "route_min": full.pair_median_min[i],
        "z": Z[i].tolist(),
        "mahalanobis": dist[i],
        "zone": full.pu_zone[i],
    }
    r["sketch_low_fare"] = (
        np.c_[april.trip_distance, april.fare_amount][low.to_numpy()][:60].round(2).tolist()
    )
    r["sketch_corr"] = float(np.corrcoef(L.T)[0, 1])
    save_result(8, {"trips": r})
    return r


if __name__ == "__main__":
    r = main()
    r.pop("sketch_points")
    print(json.dumps(r, indent=1, default=float))
