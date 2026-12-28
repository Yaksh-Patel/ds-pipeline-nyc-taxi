"""Part 11: how many trips does it take to tell two models apart?

A shadow model scores the SAME trips as the current one, so the errors can be
subtracted trip by trip. A canary or A/B split sends different trips to each
model, so the ordinary spread of trip errors gets in the way.

    python parts/part11_release.py
"""

from __future__ import annotations

import json

import numpy as np

from taxi.data import save_result, splits
from taxi.model import FINAL_PARAMS, make_pipeline

Z = 1.96 + 0.8416  # 5% two-sided test, 80% power

if __name__ == "__main__":
    tr, va, te = splits()
    y = "duration_min"
    current = make_pipeline().set_params(model__n_jobs=2).fit(tr, tr[y])
    candidate = make_pipeline(**FINAL_PARAMS).set_params(model__n_jobs=2).fit(tr, tr[y])
    e_cur = (te[y] - current.predict(te)).abs().to_numpy()
    e_new = (te[y] - candidate.predict(te)).abs().to_numpy()
    d = e_cur - e_new
    gain, sd_pair = d.mean(), d.std(ddof=1)
    var_split = e_cur.var(ddof=1) + e_new.var(ddof=1)
    r = {
        "mae_current": e_cur.mean(),
        "mae_candidate": e_new.mean(),
        "gain_min": gain,
        "sd_of_paired_difference": sd_pair,
        "sd_of_error_current": e_cur.std(ddof=1),
        "trips_shadow": int(np.ceil((Z * sd_pair / gain) ** 2)),
        "trips_split_per_arm": int(np.ceil(Z**2 * var_split / gain**2)),
    }
    r["trips_split_total_50_50"] = 2 * r["trips_split_per_arm"]
    # 5% canary: the small arm drives the variance
    v = e_new.var(ddof=1) / 0.05 + e_cur.var(ddof=1) / 0.95
    r["trips_canary_5pct_total"] = int(np.ceil(Z**2 * v / gain**2))
    save_result(11, {"release": r})
    print(json.dumps(r, indent=2, default=float))
