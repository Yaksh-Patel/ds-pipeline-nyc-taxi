"""Is the model good enough, and does it behave sensibly?

The first three run anywhere, on synthetic trips. The rest check the artefact that
would be shipped, on May 2024, and skip when it is not on this machine.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error as mae
from synthetic import make_trips

from taxi.features import ZonePairHistory
from taxi.model import make_pipeline


def test_beats_the_route_median_on_new_trips(small_model, trips):
    new = make_trips(seed=1)
    baseline = ZonePairHistory().fit(trips).transform(new)["pair_median_min"]
    assert mae(new["duration_min"], small_model.predict(new)) < 0.85 * mae(new["duration_min"], baseline)


def test_training_twice_gives_the_same_model(small_model, trips):
    again = make_pipeline(n_estimators=60, num_leaves=15).fit(trips, trips["duration_min"])
    np.testing.assert_allclose(again.predict(trips), small_model.predict(trips))


def test_learns_the_rush_hour_we_put_in(small_model, trips):
    d = trips.assign(dow=2, is_weekend=0, is_night=0)
    rush, midday = small_model.predict(d.assign(hour=17)), small_model.predict(d.assign(hour=12))
    assert (rush > midday).mean() > 0.95


# --- the shipped artefact, on real trips -------------------------------------


def test_minimum_quality(shipped_model, may):
    h = shipped_model.named_steps["history"]
    model = mae(may["duration_min"], shipped_model.predict(may))
    route = mae(may["duration_min"], h.transform(may)["pair_median_min"])
    assert model < 4.6, "worse than the agreed ceiling, in minutes"
    assert model < 0.85 * route, "not worth running over a lookup table"


def test_no_slice_is_worse_than_the_lookup_table(shipped_model, may):
    d = shipped_model.named_steps["history"].transform(may)
    d["err"] = (d["duration_min"] - shipped_model.predict(may)).abs()
    d["base"] = (d["duration_min"] - d["pair_median_min"]).abs()
    d["part_of_day"] = pd.cut(d["hour"], [-1, 5, 9, 15, 19, 23]).astype(str)
    for by in ("pu_borough", "part_of_day", "is_weekend"):
        g = d.groupby(by).agg(n=("err", "size"), err=("err", "mean"), base=("base", "mean"))
        g = g[g["n"] >= 500]
        assert (g["err"] < g["base"]).all(), f"\n{g}"


def test_invariance_passenger_count_barely_matters(shipped_model, may):
    d = may.sample(5_000, random_state=0)
    one, four = (shipped_model.predict(d.assign(passenger_count=float(k))) for k in (1, 4))
    assert np.median(np.abs(one - four)) < 1.0


def test_direction_evening_rush_is_slower_than_4am(shipped_model, may):
    d = may.query("pu_borough == 'Manhattan' and do_borough == 'Manhattan'").sample(5_000, random_state=0)
    d = d.assign(dow=2, is_weekend=0)
    rush = shipped_model.predict(d.assign(hour=17, is_night=0))
    night = shipped_model.predict(d.assign(hour=4, is_night=1))
    assert (rush > night).mean() > 0.95


def test_predictions_are_possible_trips(shipped_model, may):
    p = shipped_model.predict(may)
    assert np.isfinite(p).all() and p.min() > 0 and p.max() < 180
