"""Part 12: the numbers behind the model tests, so the limits in them are not guesses."""

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error as mae

from taxi.data import TEST, load, save_result
from taxi.model import ARTIFACTS

model = joblib.load(ARTIFACTS / "duration_model.joblib").set_params(model__n_jobs=2)
may = load(TEST)
d = model.named_steps["history"].transform(may)
pred = model.predict(may)
d["err"] = (d["duration_min"] - pred).abs()
d["base"] = (d["duration_min"] - d["pair_median_min"]).abs()
g = d.groupby("pu_borough").agg(n=("err", "size"), err=("err", "mean"), base=("base", "mean"))

s = may.sample(5_000, random_state=0)
one, four = (model.predict(s.assign(passenger_count=float(k))) for k in (1, 4))
m = may.query("pu_borough == 'Manhattan' and do_borough == 'Manhattan'").sample(5_000, random_state=0)
m = m.assign(dow=2, is_weekend=0)
rush = model.predict(m.assign(hour=17, is_night=0))
night = model.predict(m.assign(hour=4, is_night=1))

out = {
    "mae": mae(may["duration_min"], pred),
    "mae_route_median": d["base"].mean(),
    "ratio": d["err"].mean() / d["base"].mean(),
    "passenger_count_1_vs_4_median_abs_change": np.median(np.abs(one - four)),
    "passenger_count_share_moved_over_2_min": (np.abs(one - four) > 2).mean(),
    "rush_slower_than_4am_share": (rush > night).mean(),
    "rush_minus_4am_median": np.median(rush - night),
    "prediction_range": [pred.min(), pred.max()],
    "by_borough": g.to_dict("index"),
}
print(pd.Series(out).to_string())
save_result(12, {"behaviour_may": out})
