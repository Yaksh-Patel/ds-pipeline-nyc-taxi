"""Part 2: what a seed does and does not fix, and a fingerprint for the data."""

import hashlib
from pathlib import Path

import numpy as np
from sklearn.metrics import mean_absolute_error

from taxi.data import MONTHS, RAW, SEED, save_result, splits
from taxi.model import FINAL_PARAMS, make_pipeline

Y = "duration_min"


def sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


if __name__ == "__main__":
    train, valid, _ = splits()
    small = train.sample(50_000, random_state=SEED)

    def run(data=small, params=FINAL_PARAMS, threads=2, **more) -> np.ndarray:
        model = make_pipeline(**params).set_params(model__n_jobs=threads, **more)
        return model.fit(data, data[Y]).predict(valid)

    def gap(a: np.ndarray, b: np.ndarray) -> dict:
        d = np.abs(a - b)
        return {"mean_min": float(d.mean()), "max_min": float(d.max())}

    # Same seed, twice; then the same seed on a different number of threads
    first = run()
    gaps = {
        "same_seed_twice": gap(first, run()),
        "two_threads_vs_one": gap(first, run(threads=1)),
    }

    # Same 300,000 rows in a different order, untuned model. Four different shuffles.
    def moved(a: np.ndarray, b: np.ndarray) -> dict:
        d = np.abs(a - b)
        return gap(a, b) | {
            "median_min": float(np.median(d)),
            "share_over_1_min": float((d > 1).mean()),
            "count_over_5_min": int((d > 5).sum()),
            "mae_before": mean_absolute_error(valid[Y], a),
            "mae_after": mean_absolute_error(valid[Y], b),
        }

    def shuffled(s: int):
        return train.sample(frac=1, random_state=s)

    ordered = run(train, {})
    shuffles = {s: moved(ordered, run(shuffled(s), {})) for s in (1, 2, 3, 4)}
    gaps["same_rows_shuffled"] = shuffles[1]
    gaps["same_rows_four_shuffles"] = {
        "max_min": [v["max_min"] for v in shuffles.values()],
        "mae_after": [v["mae_after"] for v in shuffles.values()],
    }

    # Why? LightGBM picks its histogram bins from a random sample of 200,000 rows
    # (bin_construct_sample_cnt). Three tests of that explanation:
    # 1. let it see every row: the shuffle should stop mattering
    every_row = {"bin_construct_sample_cnt": len(train)}
    gaps["same_rows_shuffled_bins_from_all_rows"] = gap(run(train, every_row), run(shuffled(1), every_row))
    # 2. keep the row order and change only the seed of that sample: the gap should come back
    gaps["same_order_other_bin_sample_seed"] = moved(ordered, run(train, {}, model__data_random_seed=7))
    # 3. fewer rows than the sample size: nothing is sampled, so the shuffle should not matter
    half = train.iloc[:150_000]
    gaps["150k_rows_shuffled"] = gap(run(half, {}), run(half.sample(frac=1, random_state=1), {}))
    # And the documented `deterministic` switch does not cover this case
    strict = {"deterministic": True, "force_row_wise": True}
    gaps["same_rows_shuffled_deterministic"] = gap(run(train, strict), run(shuffled(1), strict))

    # Different seeds: how much of a score is luck?
    seeds = {SEED: first} | {s: run(model__random_state=s) for s in (1, 2, 3)}
    maes = {s: mean_absolute_error(valid[Y], p) for s, p in seeds.items()}

    manifest = {
        f.name: {"bytes": f.stat().st_size, "sha256": sha256(f)}
        for f in (RAW / f"yellow_tripdata_{m}.parquet" for m in MONTHS)
    }
    result = {"repro_gaps": gaps, "repro_mae_by_seed_50k_rows": maes, "manifest": manifest}
    save_result(2, result)
    print(result)
