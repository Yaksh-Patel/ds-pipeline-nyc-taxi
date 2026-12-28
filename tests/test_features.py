"""Do the features mean the same thing in training and in service?"""

import io

import joblib
import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

from taxi.data import AT_PICKUP, NOT_YET_KNOWN
from taxi.features import NUM, ZonePairHistory, is_late


def test_route_median_matches_hand_arithmetic():
    d = pd.DataFrame(
        {
            "PULocationID": [1, 1, 1, 1],
            "DOLocationID": [2, 2, 2, 3],
            "duration_min": [10.0, 12.0, 50.0, 7.0],
            "trip_distance": [2.0, 2.2, 2.4, 1.0],
        }
    )
    out = ZonePairHistory(min_trips=3).fit(d).transform(d)
    assert out["pair_median_min"].tolist() == [12, 12, 12, 11]  # 1->3 is rare: zone 1's median
    assert out["pair_median_miles"].tolist()[:3] == [2.2, 2.2, 2.2]


def test_unseen_zone_falls_back_instead_of_failing(trips):
    h = ZonePairHistory().fit(trips)
    out = h.transform(trips.head(1).assign(PULocationID=264, DOLocationID=265))
    assert out["pair_median_min"].item() == trips["duration_min"].median()
    assert out[["pair_median_miles", "pu_median_min", "do_median_min"]].notna().all(axis=None)


def test_transform_keeps_rows_and_order(trips):
    out = ZonePairHistory().fit(trips).transform(trips)
    assert_frame_equal(out[trips.columns], trips)


def test_late_means_strictly_more_than_ten_minutes_over():
    d = pd.DataFrame({"duration_min": [30.0, 30.1], "pair_median_min": [20.0, 20.0]})
    assert is_late(d).tolist() == [0, 1]


def test_prediction_ignores_everything_unknown_at_pickup(small_model, trips):
    """The leakage test: scramble what we cannot know yet, and nothing may move."""
    unknown = [c for c in [*NOT_YET_KNOWN, "duration_min"] if c in trips]
    scrambled = trips.assign(**{c: -999.0 for c in unknown})
    np.testing.assert_array_equal(small_model.predict(scrambled), small_model.predict(trips))
    small_model.predict(trips[AT_PICKUP])  # and it runs without those columns at all


def test_one_row_at_a_time_equals_the_whole_batch(small_model, trips):
    """Offline we score a table; online, one JSON body at a time. Same answer?"""
    rows = trips[AT_PICKUP].head(50)
    one_by_one = [
        small_model.predict(pd.DataFrame([rec]).astype({"passenger_count": float}))[0]
        for rec in rows.to_dict("records")
    ]
    np.testing.assert_allclose(one_by_one, small_model.predict(rows))


def test_saved_pipeline_carries_its_features(small_model, trips):
    f = io.BytesIO()
    joblib.dump(small_model, f)
    f.seek(0)
    again = joblib.load(f)
    rows = trips[AT_PICKUP].head(200)
    assert_frame_equal(
        again.named_steps["history"].transform(rows)[NUM],
        small_model.named_steps["history"].transform(rows)[NUM],
    )
    np.testing.assert_array_equal(again.predict(rows), small_model.predict(rows))
