"""Part 12: the promotion gate. Should this candidate replace the model in service?

python parts/part12_gate.py            # train three candidates, judge each one
"""

import sys

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error as mae

from taxi.data import SEED, TEST, TRAIN, VALID, load, save_result
from taxi.model import FINAL_PARAMS, make_pipeline

MARGIN = 0.05  # minutes of MAE we would not notice
SLICE_LIMIT = 0.10  # no slice may get more than 10% worse
MIN_ROWS = 500  # a slice smaller than this is too noisy to judge
AIRPORTS = [1, 132, 138]  # Newark, JFK, LaGuardia


def bootstrap_diff(diff: pd.Series, block: pd.Series | None, times: int = 2000) -> list[float]:
    """95% interval for the mean of `diff`, resampling rows, or whole blocks if given."""
    rng = np.random.default_rng(SEED)
    if block is None:
        x = diff.to_numpy()
        means = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(times)]
    else:
        g = diff.groupby(block).agg(["sum", "size"]).to_numpy()
        pick = rng.integers(0, len(g), (times, len(g)))
        means = g[pick, 0].sum(1) / g[pick, 1].sum(1)
    return [float(q) for q in np.quantile(means, [0.025, 0.975])]


def judge(current, candidate, fresh: pd.DataFrame) -> dict:
    """Compare on labelled trips that neither model was trained on."""
    y = fresh["duration_min"]
    d = pd.DataFrame(
        {"cur": (y - current.predict(fresh)).abs(), "cand": (y - candidate.predict(fresh)).abs()}
    )
    diff = d["cand"] - d["cur"]  # negative: the candidate is better
    low, high = bootstrap_diff(diff, fresh["pickup_at"].dt.date)
    # the baseline comes from the model in service: a candidate must not mark its own homework
    route = current.named_steps["history"].transform(fresh)["pair_median_min"]
    airport = fresh["PULocationID"].isin(AIRPORTS) | fresh["DOLocationID"].isin(AIRPORTS)
    slices = pd.concat(
        [
            d.groupby(fresh["pu_borough"]).agg(["mean", "size"]),
            d.groupby(airport.map({True: "airport trips", False: "other trips"})).agg(["mean", "size"]),
            d.groupby(fresh["is_night"].map({1: "night", 0: "day"})).agg(["mean", "size"]),
        ]
    )
    slices = slices[slices[("cur", "size")] >= MIN_ROWS]
    change = slices[("cand", "mean")] / slices[("cur", "mean")] - 1
    checks = {
        "beats the lookup table by 15%": bool(d["cand"].mean() < 0.85 * mae(y, route)),
        f"not worse than now by {MARGIN} min": high < MARGIN,
        "no slice more than 10% worse": bool(change.max() < SLICE_LIMIT),
    }
    return {
        "mae_current": d["cur"].mean(),
        "mae_candidate": d["cand"].mean(),
        "diff": diff.mean(),
        "ci_by_day": [low, high],
        "ci_by_row": bootstrap_diff(diff, None),
        "worst_slice": change.idxmax(),
        "worst_slice_change": change.max(),
        "slice_change": change.to_dict(),
        "checks": checks,
        "clearly_better": high < 0,
        "promote": all(checks.values()),
    }


def fit(frame: pd.DataFrame, seed: int = SEED):
    m = make_pipeline(**FINAL_PARAMS).set_params(model__n_jobs=2, model__random_state=seed)
    return m.fit(frame, frame["duration_min"])


if __name__ == "__main__":
    train, april, may = load(TRAIN), load(VALID), load(TEST)
    more = pd.concat([train, april], ignore_index=True)
    lost = more["pu_borough"] == "Brooklyn"
    current = fit(train)
    candidates = {
        "april added": fit(more),
        "new seed only": fit(train, seed=7),
        "april added, Brooklyn lost": fit(more[~lost]),
    }
    results = {name: judge(current, m, may) for name, m in candidates.items()}
    for name, r in results.items():
        print(f"\n{name}: MAE {r['mae_current']:.3f} -> {r['mae_candidate']:.3f} min")
        print(
            f"  difference {r['diff']:+.3f}, 95% interval by day {r['ci_by_day'][0]:+.3f} to {r['ci_by_day'][1]:+.3f}"
        )
        print(f"  by row {r['ci_by_row'][0]:+.3f} to {r['ci_by_row'][1]:+.3f}")
        print(f"  worst slice: {r['worst_slice']} {r['worst_slice_change']:+.1%}")
        for check, ok in r["checks"].items():
            print("  PASS" if ok else "  FAIL", check)
        print("  ->", "PROMOTE" if r["promote"] else "KEEP THE CURRENT MODEL")
    save_result(
        12, {"gate": results, "rows_lost": int(lost.sum()), "share_lost": lost.mean(), "gate_rows": len(may)}
    )
    sys.exit(0 if results["april added"]["promote"] else 1)
