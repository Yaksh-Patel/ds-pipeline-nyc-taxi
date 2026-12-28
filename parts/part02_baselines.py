"""Part 2: baselines, and what happens when late and early minutes cost different amounts.

Everything is fitted on Jan-Mar 2024 and scored on April 2024 (validation).
"""

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

from taxi.data import SEED, save_result, splits
from taxi.features import ZonePairHistory, is_late

PICKUP = ["PULocationID"]
ROUTE = ["PULocationID", "DOLocationID"]
Y = "duration_min"
LATE_COST, EARLY_COST = 3, 1  # an example: one minute late hurts three times as much


def lookup(train: pd.DataFrame, data: pd.DataFrame, levels: list[list[str]], q: float = 0.5) -> pd.Series:
    """A quantile of the training durations per group. Groups with under 5 trips use the next level."""
    out = pd.Series(np.nan, index=data.index)
    for keys in levels:
        g = train.groupby(keys)[Y]
        table = g.quantile(q)[g.size() >= 5].rename("q")
        out = out.fillna(data.join(table, on=keys)["q"])
    return out.fillna(train[Y].quantile(q))


def cost(actual: pd.Series, quoted: pd.Series) -> float:
    late = (actual - quoted).clip(lower=0)
    early = (quoted - actual).clip(lower=0)
    return float((LATE_COST * late + EARLY_COST * early).mean())


if __name__ == "__main__":
    train, valid, _ = splits()
    y = valid[Y]

    preds = {
        "overall mean": pd.Series(train[Y].mean(), index=valid.index),
        "overall median": pd.Series(train[Y].median(), index=valid.index),
        "median by hour of day": lookup(train, valid, [["hour"]]),
        "median by pickup zone": lookup(train, valid, [PICKUP]),
        "median by route": ZonePairHistory().fit(train).transform(valid)["pair_median_min"],
        "median by route and hour": lookup(train, valid, [[*ROUTE, "hour"], ROUTE, PICKUP]),
    }
    table = {
        name: {"mae": mean_absolute_error(y, p), "rmse": root_mean_squared_error(y, p)}
        for name, p in preds.items()
    }

    sweep = []
    for q in [x / 100 for x in range(30, 95, 5)]:
        quote = lookup(train, valid, [ROUTE, PICKUP], q)
        sweep.append(
            {
                "quantile": q,
                "mae": mean_absolute_error(y, quote),
                "cost": cost(y, quote),
                "share_late": float((y > quote).mean()),
                "share_over_5_min_late": float((y > quote + 5).mean()),
            }
        )

    # Why is April's best quantile above the textbook 0.75? Separate the two causes.
    # (a) No drift: quote each training trip from the other four fifths of the SAME months.
    fine = [x / 100 for x in range(70, 86)]
    fold = np.random.default_rng(SEED).integers(0, 5, len(train))
    t = train[Y]

    def same_months(q: float) -> pd.Series:
        parts = [lookup(train[fold != k], train[fold == k], [ROUTE, PICKUP], q) for k in range(5)]
        return pd.concat(parts).sort_index()

    cv_cost = {q: cost(t, same_months(q)) for q in fine}
    april_cost = {q: cost(y, lookup(train, valid, [ROUTE, PICKUP], q)) for q in fine}

    # (b) Who runs over the 0.75 quote, by how much history the route has
    seen = train.groupby(ROUTE).size().rename("n")

    def over_by_history(d: pd.DataFrame, quote: pd.Series) -> dict:
        n = d.join(seen, on=ROUTE)["n"].fillna(0)
        band = pd.cut(n, [-1, 4, 99, 1e9], labels=["under 5 trips", "5 to 99", "100 or more"])
        over = d[Y] > quote
        return {
            b: {"share_of_trips": float((band == b).mean()), "share_over": float(over[band == b].mean())}
            for b in band.cat.categories
        } | {"all": {"share_of_trips": 1.0, "share_over": float(over.mean())}}

    gap = {
        "same_months_5_fold": over_by_history(train, same_months(0.75))
        | {"best_quantile": min(cv_cost, key=cv_cost.get)},
        "april": over_by_history(valid, lookup(train, valid, [ROUTE, PICKUP], 0.75))
        | {"best_quantile": min(april_cost, key=april_cost.get)},
        "median_minutes_by_month": train.groupby("month_id")[Y].median().to_dict()
        | {"2024-04": float(y.median())},
    }

    late = is_late(ZonePairHistory().fit(train).transform(valid))
    save_result(
        2,
        {
            "split": "fit on Jan-Mar 2024, scored on Apr 2024",
            "baselines": table,
            "quote_sweep": sweep,
            "quote_gap_at_0.75": gap,
            "is_late_rate_valid": float(late.mean()),
            "always_on_time_accuracy": float(1 - late.mean()),
        },
    )
    print(pd.DataFrame(table).T.round(2))
    print(pd.DataFrame(sweep).round(3))
    print(pd.Series(gap).to_string())
    print("late rate", round(late.mean(), 4))
