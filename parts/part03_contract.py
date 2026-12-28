"""Part 3c: a data contract for the raw monthly file, written in Pandera and run on real months.

python parts/part03_contract.py
"""

from __future__ import annotations

import pandas as pd
import pandera.pandas as pa

from taxi.data import RAW, save_result

MONEY = [
    "fare_amount",
    "extra",
    "mta_tax",
    "tip_amount",
    "tolls_amount",
    "improvement_surcharge",
    "total_amount",
]
ALL_OR_NOTHING = [
    "passenger_count",
    "RatecodeID",
    "store_and_fwd_flag",
    "congestion_surcharge",
    "Airport_fee",
]


def contract(month: str) -> pa.DataFrameSchema:
    zone = pa.Column("int32", pa.Check.between(1, 265))
    return pa.DataFrameSchema(
        {
            "VendorID": pa.Column("int32", pa.Check.isin([1, 2, 6])),
            "tpep_pickup_datetime": pa.Column("datetime64[us]"),
            "tpep_dropoff_datetime": pa.Column("datetime64[us]"),
            "passenger_count": pa.Column(float, pa.Check.between(0, 9), nullable=True),
            "trip_distance": pa.Column(float, pa.Check.ge(0)),
            "RatecodeID": pa.Column(float, pa.Check.isin([1, 2, 3, 4, 5, 6, 99]), nullable=True),
            "store_and_fwd_flag": pa.Column(str, pa.Check.isin(["Y", "N"]), nullable=True),
            "PULocationID": zone,
            "DOLocationID": zone,
            "payment_type": pa.Column("int64", pa.Check.between(0, 6)),
            **{c: pa.Column(float) for c in MONEY},
            "congestion_surcharge": pa.Column(float, nullable=True),
            "Airport_fee": pa.Column(float, nullable=True),
        },
        checks=[
            pa.Check(lambda d: 2_000_000 < len(d) < 5_000_000, name="row count is plausible"),
            pa.Check(
                lambda d: d["passenger_count"].isna().mean() < 0.15, name="under 15% missing passenger_count"
            ),
            pa.Check(
                lambda d: d["tpep_pickup_datetime"].dt.strftime("%Y-%m").ne(month).mean() < 0.001,
                name="under 0.1% of pickups outside the month",
            ),
            pa.Check(
                lambda d: d[ALL_OR_NOTHING].isna().sum(axis=1).isin([0, 5]).all(),
                name="the five optional fields go missing together",
            ),
        ],
        strict=True,  # a column we have never seen is an error, not a surprise
    )


def check(month: str) -> list[dict]:
    d = pd.read_parquet(RAW / f"yellow_tripdata_{month}.parquet")
    try:
        contract(month).validate(d, lazy=True)  # lazy: collect every failure, then raise
        return []
    except pa.errors.SchemaErrors as e:
        f = e.failure_cases
        g = f.groupby(["column", "check"], dropna=False)["failure_case"]
        return [
            {"column": str(c), "check": str(k), "rows": len(v), "example": str(v.iloc[0])} for (c, k), v in g
        ]


if __name__ == "__main__":
    r = {m: check(m) for m in ["2024-01", "2024-03", "2024-05", "2025-01"]}
    save_result(3, {"contract": r})
    for m, fails in r.items():
        print(m, "PASS" if not fails else "")
        for f in fails:
            print("   ", f)
