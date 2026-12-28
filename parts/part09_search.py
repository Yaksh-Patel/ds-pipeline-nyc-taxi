"""Part 9: the same small budget spent by several search methods on the duration model.

python parts/part09_search.py grid|random|hyperopt|hyperopt10|optuna|halving   # about a minute each
python parts/part09_search.py report                                # summary -> results/part09.json

To make 24 trials x 5 seeds per method affordable this uses 15,000 training trips and
smaller trees than the real study in taxi.model.tune. May (the test month) is never loaded.
"""

import json
import logging
import sys
import time

import lightgbm as lgb
import numpy as np
from sklearn.metrics import mean_absolute_error

from taxi.data import ROOT, SEED, TRAIN, VALID, load, save_result
from taxi.model import make_pipeline

OUT = ROOT / "artifacts/part09"
Y, TRIALS, SEEDS = "duration_min", 24, range(5)


def data():
    """15k training trips; April 1-15 steers the search, April 16-30 is only read afterwards."""
    train = load(TRAIN).sample(15_000, random_state=SEED)
    april = load(VALID)
    early = april["pickup_at"].dt.day <= 15
    prepare = make_pipeline()[:-1]  # everything except the model: no hyperparameters in there
    Xt = prepare.fit_transform(train)
    parts = [(prepare.transform(d), d[Y].to_numpy()) for d in (april[early], april[~early])]
    return Xt, train[Y].to_numpy(), *parts


def model(p):
    whole = {"n_estimators", "num_leaves", "min_child_samples"}
    p = {k: round(v) if k in whole else float(v) for k, v in p.items()}
    return lgb.LGBMRegressor(objective="l1", random_state=SEED, n_jobs=2, verbose=-1, **p)


class Scorer:
    """Fits one configuration, remembers its score on both halves of April."""

    def __init__(self):
        self.Xt, self.yt, self.search, self.fresh = data()
        self.log = []

    def __call__(self, p):
        t = time.perf_counter()
        m = model(p).fit(self.Xt, self.yt)
        s, f = (mean_absolute_error(y, m.predict(X)) for X, y in (self.search, self.fresh))
        whole = {k: float(v) for k, v in p.items()}
        self.log.append({"params": whole, "mae": s, "fresh": f, "seconds": time.perf_counter() - t})
        return s


# ---- the same ranges for everybody -------------------------------------------------
RANGES = {  # name: (low, high, log scale?)
    "n_estimators": (50, 300, False),
    "learning_rate": (0.02, 0.3, True),
    "num_leaves": (7, 127, True),
    "min_child_samples": (5, 100, True),
    "colsample_bytree": (0.5, 1.0, False),
    "reg_lambda": (1e-3, 10, True),
}


def run_grid(score, seed):
    from sklearn.model_selection import ParameterGrid

    grid = {
        "n_estimators": [100, 300],
        "learning_rate": [0.03, 0.1, 0.3],
        "num_leaves": [15, 63],
        "min_child_samples": [10, 50],
    }  # 2 x 3 x 2 x 2 = 24, and two hyperparameters never get a turn
    for p in ParameterGrid(grid):
        score(p)


def run_random(score, seed):
    from scipy.stats import loguniform, uniform
    from sklearn.model_selection import ParameterSampler

    space = {k: loguniform(a, b) if log else uniform(a, b - a) for k, (a, b, log) in RANGES.items()}
    for p in ParameterSampler(space, n_iter=TRIALS, random_state=seed):
        score(p)


def run_hyperopt(score, seed, startup=20):
    from functools import partial

    from hyperopt import Trials, fmin, hp, tpe

    space = {
        k: hp.loguniform(k, np.log(a), np.log(b)) if log else hp.uniform(k, a, b)
        for k, (a, b, log) in RANGES.items()
    }
    algo = partial(tpe.suggest, n_startup_jobs=startup)  # 20 random trials first is its default
    fmin(score, space, algo=algo, max_evals=TRIALS, trials=Trials(),
         rstate=np.random.default_rng(seed), show_progressbar=False)  # fmt: skip


def run_hyperopt10(score, seed):
    run_hyperopt(score, seed, startup=10)  # Optuna's default, for a like-for-like run


def run_optuna(score, seed):
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objective(trial):
        return score({k: trial.suggest_float(k, a, b, log=log) for k, (a, b, log) in RANGES.items()})

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=TRIALS)


def run_halving(_):
    """Successive halving by hand: 27 configurations, trees as the budget, keep the best third."""
    from scipy.stats import loguniform, uniform
    from sklearn.model_selection import ParameterSampler

    Xt, yt, (Xs, ys), (Xf, yf) = data()
    space = {k: loguniform(a, b) if log else uniform(a, b - a) for k, (a, b, log) in RANGES.items()}
    space.pop("n_estimators")
    alive, rungs, spent = list(ParameterSampler(space, n_iter=27, random_state=SEED)), [], 0
    t = time.perf_counter()
    boosters = [None] * len(alive)
    for trees, add in ((11, 11), (33, 22), (100, 67), (300, 200)):
        for i, p in enumerate(alive):  # carry on from the trees already grown
            m = model(p | {"n_estimators": add})
            boosters[i] = m.fit(Xt, yt, init_model=boosters[i])
            spent += add
        maes = [mean_absolute_error(ys, b.predict(Xs)) for b in boosters]
        rungs.append({"trees": trees, "alive": len(alive), "best_mae": min(maes), "worst_mae": max(maes)})
        keep = np.argsort(maes)[: max(1, len(alive) // 3)]
        if trees < 300:
            alive, boosters = [alive[i] for i in keep], [boosters[i] for i in keep]
    return {
        "rungs": rungs, "trees_grown": spent, "trees_if_all_run_to_300": 27 * 300,
        "seconds": time.perf_counter() - t, "params": alive[0],
        "mae": min(maes), "fresh": mean_absolute_error(yf, boosters[0].predict(Xf)),
    }  # fmt: skip


def report():
    runs = {m: json.loads((OUT / f"search_{m}.json").read_text()) for m in
            ("grid", "random", "hyperopt", "hyperopt10", "optuna", "halving")}  # fmt: skip
    out = {"trials": TRIALS, "seeds": len(SEEDS), "default": runs["grid"]["default"]}
    for m in ("grid", "random", "hyperopt", "hyperopt10", "optuna"):
        logs = runs[m]["logs"]
        best = [min(log, key=lambda r: r["mae"]) for log in logs]
        curves = np.array([np.minimum.accumulate([r["mae"] for r in log]) for log in logs])
        out[m] = {
            "best_mae_per_seed": [b["mae"] for b in best],
            "best_mae_mean": np.mean([b["mae"] for b in best]),
            "fresh_mae_mean": np.mean([b["fresh"] for b in best]),
            "curve_mean": curves.mean(0).tolist(),
            "curve_min": curves.min(0).tolist(),
            "curve_max": curves.max(0).tolist(),
            "sd_across_seeds": np.std([b["mae"] for b in best], ddof=1) if len(best) > 1 else 0,
            "trial_mean": np.mean([[r["mae"] for r in log] for log in logs], axis=0).tolist(),
            "mean_trials_1_10": np.mean([[r["mae"] for r in log[:10]] for log in logs]),
            "mean_trials_11_20": np.mean([[r["mae"] for r in log[10:20]] for log in logs]),
            "mean_trials_21_24": np.mean([[r["mae"] for r in log[20:]] for log in logs]),
            "seconds_per_search": np.mean([sum(r["seconds"] for r in log) for log in logs]),
            "best_params": min(best, key=lambda b: b["mae"])["params"],
        }
    out["halving"] = runs["halving"]
    save_result(9, {"search": out})
    print(
        {
            k: {a: b for a, b in v.items() if not isinstance(b, list)}
            for k, v in out.items()
            if isinstance(v, dict)
        }
    )


if __name__ == "__main__":
    logging.getLogger("hyperopt").setLevel(logging.WARNING)
    OUT.mkdir(parents=True, exist_ok=True)
    what = sys.argv[1]
    if what == "report":
        report()
    elif what == "halving":
        (OUT / "search_halving.json").write_text(json.dumps(run_halving(None), default=float))
    else:
        score, logs = Scorer(), []
        extra = {}
        if what == "grid":
            score({})
            extra = {"default": score.log.pop()}
        for seed in [0] if what == "grid" else SEEDS:
            score.log = []
            globals()[f"run_{what}"](score, seed)
            logs.append(score.log)
        (OUT / f"search_{what}.json").write_text(json.dumps({"logs": logs} | extra))
