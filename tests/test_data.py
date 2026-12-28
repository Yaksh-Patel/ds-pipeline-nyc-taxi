"""Is the data what the code thinks it is?"""

import pandas as pd
import pandera.pandas as pa
import pytest

from taxi import data

CONTRACT = pa.DataFrameSchema(
    {
        "duration_min": pa.Column(float, pa.Check.in_range(1, 180)),
        "trip_distance": pa.Column(float, pa.Check.in_range(0, 100, include_min=False)),
        "PULocationID": pa.Column(int, pa.Check.in_range(1, 265)),
        "DOLocationID": pa.Column(int, pa.Check.in_range(1, 265)),
        "hour": pa.Column(int, pa.Check.in_range(0, 23)),
        "dow": pa.Column(int, pa.Check.in_range(0, 6)),
        # missing is allowed, but a jump past 25% means something changed upstream
        "passenger_count": pa.Column(
            float, pa.Check(lambda s: s.isna().mean() < 0.25, ignore_na=False), nullable=True
        ),
    },
    coerce=True,
)


def raw_row(**changes) -> dict:
    ok = {
        "tpep_pickup_datetime": pd.Timestamp("2024-01-10 08:00"),
        "tpep_dropoff_datetime": pd.Timestamp("2024-01-10 08:15"),
        "trip_distance": 2.0, "passenger_count": 1, "VendorID": 1, "RatecodeID": 1,
        "PULocationID": 1, "DOLocationID": 2, "payment_type": 1, "fare_amount": 12.0,
        "extra": 0.0, "tolls_amount": 0.0, "congestion_surcharge": 2.5, "Airport_fee": 0.0,
        "tip_amount": 2.0, "total_amount": 16.5,
    }  # fmt: skip
    return ok | changes


BAD_ROWS = {
    "refund": raw_row(fare_amount=-12.0, total_amount=-16.5),
    "stray date": raw_row(
        tpep_pickup_datetime=pd.Timestamp("2009-01-01 08:00"),
        tpep_dropoff_datetime=pd.Timestamp("2009-01-01 08:15"),
    ),
    "meter left on": raw_row(tpep_dropoff_datetime=pd.Timestamp("2024-01-11 07:59")),
    "never moved": raw_row(trip_distance=0.0),
}


@pytest.fixture
def raw_folder(tmp_path, monkeypatch):
    """A raw folder with a two-zone lookup; the test decides what trips go in it."""
    pd.DataFrame({"LocationID": [1, 2], "Borough": ["Queens", "Bronx"], "Zone": ["A", "B"]}).to_csv(
        tmp_path / "taxi_zone_lookup.csv", index=False
    )
    monkeypatch.setattr(data, "RAW", tmp_path)
    return tmp_path


@pytest.mark.parametrize("name", BAD_ROWS)
def test_cleaning_drops_bad_rows_and_keeps_good_ones(raw_folder, name):
    pd.DataFrame([raw_row(), BAD_ROWS[name]]).to_parquet(raw_folder / "yellow_tripdata_2024-01.parquet")
    out = data.build("2024-01")
    assert len(out) == 1
    assert out["duration_min"].item() == 15
    assert out["pu_borough"].item() == "Queens"


def test_calendar_columns_mean_what_the_model_expects(raw_folder):
    """Monday is 0; night is 22:00 to 05:59."""
    at = pd.to_datetime(["2024-01-01 05:59", "2024-01-01 06:00", "2024-01-06 22:00"])  # Mon, Mon, Sat
    rows = [raw_row(tpep_pickup_datetime=t, tpep_dropoff_datetime=t + pd.Timedelta("9min")) for t in at]
    pd.DataFrame(rows).to_parquet(raw_folder / "yellow_tripdata_2024-01.parquet")
    out = data.build("2024-01").sort_values("pickup_at")
    assert out["dow"].tolist() == [0, 0, 5]
    assert out["is_weekend"].tolist() == [0, 0, 1]
    assert out["is_night"].tolist() == [1, 0, 1]


def test_contract_accepts_good_trips(trips):
    CONTRACT.validate(trips)


@pytest.mark.parametrize(
    "column, value", [("duration_min", -3.0), ("PULocationID", 999), ("passenger_count", float("nan"))]
)
def test_contract_rejects_broken_trips(trips, column, value):
    with pytest.raises(pa.errors.SchemaError):
        CONTRACT.validate(trips.assign(**{column: value}))


def test_no_month_is_in_two_splits():
    months = data.TRAIN + data.VALID + data.TEST
    assert len(months) == len(set(months))
    assert max(data.TRAIN) < min(data.VALID) < min(data.TEST)


def test_real_month_meets_the_contract(may):
    CONTRACT.validate(may)
