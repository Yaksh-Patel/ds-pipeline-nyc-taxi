"""Part 4, uncertainty: why one filled-in table is too sure of itself, and what multiple imputation adds.

Question: by what percentage does trip time rise when distance rises by 1%? That is an explanation, not
a prediction, so metered distance is allowed. Hide ~40% of the distances, long trips more often, and
estimate it again many times: once on simulated trips that obey the textbook model, once on real ones.
"""

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.impute import IterativeImputer

from taxi.data import SEED, TRAIN, load, save_result
from taxi.features import ZonePairHistory

M, N = 20, 500


def slope(x, y):
    """OLS slope of y on x, its variance (HC3: allows unequal scatter), and residual df."""
    Z = np.column_stack([x, np.ones(len(x))])
    inv = np.linalg.inv(Z.T @ Z)
    b = inv @ Z.T @ y
    e = (y - Z @ b) / (1 - np.einsum("ij,jk,ik->i", Z, inv, Z))
    return b[0], (inv @ ((Z * (e**2)[:, None]).T @ Z) @ inv)[0, 0], len(y) - 2


def rubin(est, var, df_full):
    """Pool m estimates: average them, and add their disagreement to the variance."""
    m, q = len(est), np.mean(est)
    within, between = np.mean(var), np.var(est, ddof=1)
    total = within + (1 + 1 / m) * between
    lam = (1 + 1 / m) * between / total
    old = (m - 1) / lam**2
    obs = (df_full + 1) / (df_full + 3) * df_full * (1 - lam)
    return q, total, old * obs / (old + obs)  # Barnard-Rubin degrees of freedom


def fill(table, seed=0, draw=False):
    imp = IterativeImputer(sample_posterior=draw, max_iter=2, random_state=seed)
    return imp.fit_transform(table)[:, 0]


def experiment(x, y, others, rng):
    """`others`: extra columns that help guess the distance but are not in the final regression."""
    out = {"nothing missing": slope(x, y)}
    p = 0.8 * stats.rankdata(y) / len(y)  # long trips lose their distance more often: 40% on average
    g = np.where(rng.random(len(y)) < p, np.nan, x)
    ok = ~np.isnan(g)
    out["complete rows only"] = slope(g[ok], y[ok])
    out["mean"] = slope(np.where(ok, g, g[ok].mean()), y)
    table = np.column_stack([g, y, *others])  # the outcome belongs in here when the goal is explanation
    out["best guess, once"] = slope(fill(table), y)
    fits = [slope(fill(table, seed=i, draw=True), y) for i in range(M)]
    out["random draw, once"] = fits[0]
    out["multiple, m = 20"] = rubin([f[0] for f in fits], [f[1] for f in fits], fits[0][2])
    return out


def repeat(sample, truth, times):
    rng, rows = np.random.default_rng(SEED), []
    for i in range(times):
        for k, (b, v, df) in experiment(*sample(rng), rng).items():
            half = stats.t.ppf(0.975, df) * np.sqrt(v)
            rows.append((k, b, np.sqrt(v), b - half, b + half, b - half <= truth <= b + half))
    t = pd.DataFrame(rows, columns=["method", "slope", "se", "low", "high", "covers"])
    g = t.groupby("method", sort=False).agg(
        mean_slope=("slope", "mean"), true_spread=("slope", "std"), claimed_se=("se", "mean"),
        coverage=("covers", "mean"))  # fmt: skip
    first = {k: v[["slope", "low", "high", "covers"]].head(25).round(4).to_numpy().tolist()
             for k, v in t.groupby("method", sort=False)}  # fmt: skip
    return g, first


if __name__ == "__main__":
    d = load(TRAIN)
    d = ZonePairHistory().fit(d).transform(d)
    d = d[d["trip_distance"] >= 0.2]  # a trip of a few metres has no meaningful distance
    x, y = np.log(d["trip_distance"].to_numpy()), np.log(d["duration_min"].to_numpy())
    route = np.log(d["pair_median_miles"].clip(lower=0.1).to_numpy())
    truth = slope(x, y)[0]
    noise = (y - y.mean() - truth * (x - x.mean())).std()
    r = {"truth": truth, "m": M, "n": N}

    def simulated(rng):  # same averages, spreads and slope as the taxi data, but perfectly well-behaved
        a = rng.normal(x.mean(), x.std(), N)
        return a, y.mean() + truth * (a - x.mean()) + rng.normal(0, noise, N), []

    def real(rng, helper):
        i = rng.choice(len(x), N, replace=False)
        return x[i], y[i], [route[i]] if helper else []

    for name, sample, times in (
        ("simulated", simulated, 500),
        ("real", lambda g: real(g, False), 300),
        ("real_with_route_miles", lambda g: real(g, True), 300),
    ):
        table, first = repeat(sample, truth, times)
        r[name] = {"repeats": times, "table": table.T.to_dict()}
        if name == "simulated":
            r[name]["first_25"] = first
        print(name, round(truth, 4), "\n", table.round(4).to_string())
    save_result(4, {"multiple_imputation": r})
