"""Part 2: four checks to make before anyone promises a model."""

import duckdb
import pandas as pd
from sklearn.metrics import mean_absolute_error

from taxi.data import AT_PICKUP, NOT_YET_KNOWN, RAW, SEED, save_result, splits
from taxi.model import make_pipeline

ROUTE = ["PULocationID", "DOLocationID"]
Y = "duration_min"

if __name__ == "__main__":
    train, valid, _ = splits()

    # 1. Is there enough history behind each thing we want to predict for?
    per_route = train.groupby(ROUTE).size()
    seen = valid.join(per_route.rename("n"), on=ROUTE)["n"].fillna(0)
    coverage = {
        "routes_in_train": len(per_route),
        "routes_with_5_plus": int((per_route >= 5).sum()),
        "valid_trips_on_routes_with_5_plus": float((seen >= 5).mean()),
        "valid_trips_on_unseen_routes": float((seen == 0).mean()),
    }

    # 2. Which columns exist at the moment of prediction, and how complete are they?
    columns = {
        "known_at_pickup": len(AT_PICKUP),
        "not_yet_known": len(NOT_YET_KNOWN),
        "missing_share_train": train[AT_PICKUP].isna().mean().loc[lambda s: s > 0].to_dict(),
    }

    # 3. How much do trips differ when route, date and hour are all the same? (every April trip)
    noise = duckdb.sql(f"""
        WITH t AS (
          SELECT PULocationID pu, DOLocationID dest, date_trunc('hour', tpep_pickup_datetime) h,
                 date_diff('second', tpep_pickup_datetime, tpep_dropoff_datetime) / 60.0 AS m
          FROM read_parquet('{RAW}/yellow_tripdata_2024-04.parquet')
          WHERE m BETWEEN 1 AND 180 AND trip_distance > 0 AND trip_distance < 100
            AND fare_amount > 0 AND total_amount > 0
            AND strftime(tpep_pickup_datetime, '%Y-%m') = '2024-04'),
        w AS (SELECT *, median(m) OVER (PARTITION BY pu, dest, h) AS same_hour,
                     median(m) OVER (PARTITION BY pu, dest) AS same_route,
                     count(*) OVER (PARTITION BY pu, dest, h) AS n FROM t)
        SELECT count(*) AS trips, avg(m) AS mean_minutes,
               avg(abs(m - same_route)) AS mae_around_route_median,
               avg(abs(m - same_hour)) AS mae_around_same_hour_median
        FROM w WHERE n >= 10""").df()

    # 4. Would more rows help? Same untuned model, growing training sets, same validation month.
    curve = {}
    for n in [1_000, 3_000, 10_000, 30_000, 100_000, 300_000]:
        part = train.sample(n, random_state=SEED)
        model = make_pipeline().set_params(model__n_jobs=2).fit(part, part[Y])
        curve[n] = mean_absolute_error(valid[Y], model.predict(valid))

    result = {
        "coverage": coverage,
        "columns": columns,
        "same_route_same_hour": noise.iloc[0].to_dict(),
        "learning_curve_valid_mae": curve,
    }
    save_result(2, result)
    print(pd.Series(result).to_string())
