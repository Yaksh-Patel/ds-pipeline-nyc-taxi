"""Part 4, what three ways of filling look like on a scatter plot (the numbers behind one sketch)."""

import numpy as np
from scipy import stats
from sklearn.impute import IterativeImputer

from taxi.data import SEED, TRAIN, load, save_result

d = load(TRAIN).query("trip_distance >= 0.2").sample(140, random_state=SEED)
x, y = np.log(d["trip_distance"].to_numpy()), np.log(d["duration_min"].to_numpy())
rng = np.random.default_rng(SEED)
gone = rng.random(len(x)) < 0.8 * stats.rankdata(y) / len(y)
g = np.where(gone, np.nan, x)
filled = {
    "truth": x,
    "mean": np.where(gone, x[~gone].mean(), x),
    "best guess": IterativeImputer(random_state=0).fit_transform(np.column_stack([g, y]))[:, 0],
    "random draw": IterativeImputer(random_state=0, sample_posterior=True).fit_transform(
        np.column_stack([g, y]))[:, 0],
}  # fmt: skip
save_result(4, {"geometry": {
    "y": y.round(2).tolist(),
    "gone": gone.astype(int).tolist(),
    "corr": {k: float(np.corrcoef(v, y)[0, 1]) for k, v in filled.items()},
    "sd": {k: float(v.std()) for k, v in filled.items()},
    "points": {k: v.round(2).tolist() for k, v in filled.items()},
}})  # fmt: skip
print({k: (round(np.corrcoef(v, y)[0, 1], 3), round(v.std(), 3)) for k, v in filled.items()}, gone.mean())
