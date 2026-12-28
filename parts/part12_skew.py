"""Part 12: what training/serving skew costs. The model is untouched; its inputs are not.

Each bug below is a small mistake in a serving layer. Nothing crashes. We score May 2024
with the shipped artefact and see what the mistake does to the error.
"""

import joblib
from sklearn.metrics import mean_absolute_error as mae

from taxi.data import TEST, load, save_result
from taxi.model import ARTIFACTS

model = joblib.load(ARTIFACTS / "duration_model.joblib").set_params(model__n_jobs=2)
may = load(TEST)


def utc(d):
    h = d["hour"] + 4  # New York is UTC-4 in May
    o = d.assign(hour=h % 24, dow=(d["dow"] + (h >= 24)) % 7)
    return o.assign(
        is_night=((o["hour"] >= 22) | (o["hour"] < 6)).astype(int), is_weekend=(o["dow"] >= 5).astype(int)
    )


BUGS = {
    "none": lambda d: d,
    "hour sent in UTC": utc,
    "pickup and drop-off swapped": lambda d: d.rename(
        columns={"PULocationID": "DOLocationID", "DOLocationID": "PULocationID",
                 "pu_borough": "do_borough", "do_borough": "pu_borough"}),
    "weekday counted from Sunday = 0": lambda d: d.assign(dow=(d["dow"] + 1) % 7),
    "borough names in lower case": lambda d: d.assign(
        pu_borough=d["pu_borough"].str.lower(), do_borough=d["do_borough"].str.lower()),
    "passenger_count filled with 0": lambda d: d.assign(passenger_count=d["passenger_count"].fillna(0)),
}  # fmt: skip

out = {name: mae(may["duration_min"], model.predict(bug(may))) for name, bug in BUGS.items()}
h = model.named_steps["history"].transform(may)  # this one sits inside the pipeline, after the lookup
out["route miles turned into km"] = mae(
    may["duration_min"], model[1:].predict(h.assign(pair_median_miles=h["pair_median_miles"] * 1.609))
)
for name, v in out.items():
    print(f"{name:34s} MAE {v:.2f}  ({v - out['none']:+.2f})")
save_result(12, {"skew_mae_may": out})
