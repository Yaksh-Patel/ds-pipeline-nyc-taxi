"""Part 9: the traps around the search. Run after part09_search.py random.

python parts/part09_design.py curse|features|stopping|pareto|pruning|nested
"""

import json
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from part09_search import OUT, RANGES, Y, data, model
from sklearn.metrics import mean_absolute_error

from taxi.data import SEED, TRAIN, VALID, load, save_result
from taxi.features import NUM
from taxi.model import FINAL_PARAMS, make_pipeline


def curse():
    """Pick the winner of 60 random trials on n validation trips; score it on the other trips."""
    Xt, yt, (Xs, ys), (Xf, yf) = data()
    logs = json.loads((OUT / "search_random.json").read_text())["logs"]
    trials = [r["params"] for log in logs for r in log][:60]
    X, y = np.vstack([Xs, Xf]), np.concatenate([ys, yf])
    err = np.column_stack([np.abs(y - model(p).fit(Xt, yt).predict(X)) for p in trials])
    truth, rng, rows = err.mean(0), np.random.default_rng(SEED), []
    for n in (200, 1000, 5000, 20_000):
        claimed, real = [], []
        for _ in range(500):  # 500 imaginary validation sets of this size
            i = rng.choice(len(y), n, replace=False)
            s = err[i].mean(0)
            w = s.argmin()
            claimed.append(s[w])
            real.append((truth[w] * len(y) - err[i, w].sum()) / (len(y) - n))
        rows.append({"n": n, "claimed": np.mean(claimed), "real": np.mean(real),
                     "optimism": np.mean(real) - np.mean(claimed),
                     "best_possible": truth.min()})  # fmt: skip
    # which knob moved the score? all 120 random trials, Optuna's importance measure
    import optuna

    optuna.logging.set_verbosity(optuna.logging.ERROR)
    study = optuna.create_study()
    dist = {k: optuna.distributions.FloatDistribution(a, b, log=g) for k, (a, b, g) in RANGES.items()}
    for r in (r for log in logs for r in log):
        study.add_trial(optuna.trial.create_trial(params=r["params"], distributions=dist, value=r["mae"]))
    from optuna.importance import FanovaImportanceEvaluator, PedAnovaImportanceEvaluator

    imp = {}
    judges = {"ped_anova": PedAnovaImportanceEvaluator(), "fanova": FanovaImportanceEvaluator(seed=SEED)}
    for name, ev in judges.items():
        imp[name] = optuna.importance.get_param_importances(study, evaluator=ev)
    save_result(9, {"winners_curse": rows, "importance": imp})
    print(pd.DataFrame(rows), imp)


def features():
    """Full training months, April MAE: what did features buy, what did tuning buy?"""
    train, april = load(TRAIN), load(VALID)
    history = [c for c in NUM if c.endswith(("_min", "_miles"))]
    out = {}
    for name, drop, p in (
        ("default_no_history", True, {}),
        ("default", False, {}),
        ("default_500_trees", False, {"n_estimators": 500}),
        ("tuned_no_history", True, FINAL_PARAMS),
        ("tuned", False, FINAL_PARAMS),
    ):
        pipe = make_pipeline(**p).set_params(model__n_jobs=2)
        if drop:
            (num, how, _), cat = pipe.named_steps["columns"].transformers
            pipe.named_steps["columns"].transformers = [(num, how, [c for c in NUM if c not in history]), cat]
        t0 = time.perf_counter()
        pipe.fit(train, train[Y])
        out[name] = {
            "mae": mean_absolute_error(april[Y], pipe.predict(april)),
            "fit_s": time.perf_counter() - t0,
        }
        print(name, out[name], flush=True)
    save_result(9, {"features_vs_tuning": out})


def stopping():
    """Early stopping, and how many trees to use when refitting on more data. April judges."""
    jan_feb, march = (
        load(TRAIN[:2]).sample(60_000, random_state=SEED),
        load(TRAIN[2:]).sample(30_000, random_state=SEED),
    )
    april = load(VALID)
    base = {k: v for k, v in FINAL_PARAMS.items() if k not in ("n_estimators", "learning_rate")} | {
        "num_leaves": 63
    }
    prep = make_pipeline()[:-1]
    Xt, Xm = prep.fit_transform(jan_feb), prep.transform(march)
    out = {}
    for lr in (0.2, 0.1, 0.05):
        t0 = time.perf_counter()
        m = lgb.LGBMRegressor(
            objective="l1",
            n_estimators=3000,
            learning_rate=lr,
            random_state=SEED,
            n_jobs=2,
            verbose=-1,
            **base,
        )
        m.fit(Xt, jan_feb[Y], eval_X=Xm, eval_y=march[Y], callbacks=[lgb.early_stopping(50, verbose=False)])
        out[str(lr)] = {"trees": m.best_iteration_, "march_mae": m.best_score_["valid_0"]["l1"],
                        "april_mae": mean_absolute_error(april[Y], m.predict(prep.transform(april))),
                        "seconds": time.perf_counter() - t0}  # fmt: skip
        print(lr, out[str(lr)], flush=True)
    best = out["0.1"]["trees"]
    both, refit = pd.concat([jan_feb, march], ignore_index=True), {"march_held_out": out["0.1"]["april_mae"]}
    for name, n in (("same_trees", best), ("trees_scaled_by_rows", round(best * 1.5))):
        p = make_pipeline(n_estimators=n, learning_rate=0.1, **base).set_params(model__n_jobs=2)
        refit[name] = {
            "trees": n,
            "april_mae": mean_absolute_error(april[Y], p.fit(both, both[Y]).predict(april)),
        }
        print(name, refit[name], flush=True)
    save_result(9, {"early_stopping": out, "refit_trees": refit})


def pareto():
    """Two objectives at once: April 1-15 error, and the size of the saved model."""
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    Xt, yt, (Xs, ys), _ = data()

    def objective(trial):
        p = {k: trial.suggest_float(k, a, b, log=g) for k, (a, b, g) in RANGES.items()}
        m = model(p).fit(Xt, yt)
        return mean_absolute_error(ys, m.predict(Xs)), len(m.booster_.model_to_string()) / 1e6

    study = optuna.create_study(
        directions=["minimize", "minimize"], sampler=optuna.samplers.TPESampler(seed=SEED)
    )
    study.optimize(objective, n_trials=40)
    front = sorted([t.values[1], t.values[0]] for t in study.best_trials)
    save_result(
        9,
        {"pareto": {"trials": 40, "all": [[t.values[1], t.values[0]] for t in study.trials], "front": front}},
    )
    print(front)


def pruning():
    """60 Optuna trials that report every 25 trees and stop when behind the median trial."""
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    Xt, yt, (Xs, ys), (Xf, yf) = data()
    grown = []

    def reporter(trial):
        def callback(env):
            grown[-1] = env.iteration + 1
            if grown[-1] % 25 == 0:
                trial.report(env.evaluation_result_list[0][2], step=grown[-1])
                if trial.should_prune():
                    raise optuna.TrialPruned

        return callback

    def objective(trial):
        p = {k: trial.suggest_float(k, a, b, log=g) for k, (a, b, g) in RANGES.items() if k != "n_estimators"}
        grown.append(0)
        m = model(p | {"n_estimators": 300})
        m.fit(Xt, yt, eval_X=Xs, eval_y=ys, eval_metric="l1", callbacks=[reporter(trial)])
        return mean_absolute_error(ys, m.predict(Xs))

    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=SEED),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=50),
    )
    t0 = time.perf_counter()
    study.optimize(objective, n_trials=60)
    pruned = sum(t.state == optuna.trial.TrialState.PRUNED for t in study.trials)
    best = model(study.best_params | {"n_estimators": 300}).fit(Xt, yt)
    out = {"trials": 60, "pruned": pruned, "trees_grown": sum(grown), "trees_without_pruning": 60 * 300,
           "best_mae": study.best_value, "fresh_mae": mean_absolute_error(yf, best.predict(Xf)),
           "seconds": time.perf_counter() - t0}  # fmt: skip
    save_result(9, {"pruning": out})
    print(out)


def nested():
    """Nested cross-validation on a small public data set, against the best score of a plain search."""
    from scipy.stats import loguniform
    from sklearn.datasets import load_diabetes
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import KFold, RandomizedSearchCV, cross_val_score
    from sklearn.tree import DecisionTreeRegressor

    X, y = load_diabetes(return_X_y=True)
    inner, outer = KFold(5, shuffle=True, random_state=0), KFold(5, shuffle=True, random_state=1)
    tree = {
        "max_depth": range(1, 21),
        "min_samples_leaf": range(1, 41),
        "max_features": np.linspace(0.1, 1, 10),
    }
    out = {"rows": len(y)}
    for name, est, space, n in (
        ("ridge", Ridge(), {"alpha": loguniform(1e-4, 1e2)}, 20),
        ("tree", DecisionTreeRegressor(random_state=0), tree, 100),
    ):
        search = RandomizedSearchCV(
            est, space, n_iter=n, cv=inner, scoring="neg_mean_absolute_error", random_state=0
        )
        scores = -cross_val_score(search, X, y, cv=outer, scoring="neg_mean_absolute_error")
        out[name] = {
            "best_inner": -search.fit(X, y).best_score_,
            "nested": scores.mean(),
            "nested_sd": scores.std(ddof=1),
        }
    save_result(9, {"nested": out})
    print(out)


if __name__ == "__main__":
    globals()[sys.argv[1]]()
