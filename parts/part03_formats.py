"""Part 3a: the same million trips in six formats, partitioning, and two engines.

python parts/part03_formats.py
"""

from __future__ import annotations

import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import duckdb
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from pyarrow import orc

from taxi.data import MONTHS, RAW, save_result

TWO = ["tpep_pickup_datetime", "trip_distance"]
JAN = RAW / "yellow_tripdata_2024-01.parquet"


def timed(fn, runs: int = 3) -> float:
    """Median wall-clock seconds. The first, cold-cache run is thrown away."""
    fn()
    t = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        t.append(time.perf_counter() - t0)
    return statistics.median(t)


def compare_formats(tmp: Path) -> dict:
    table = pq.read_table(JAN).slice(0, 1_000_000)
    df = table.to_pandas()
    files = {
        "json_lines": tmp / "t.jsonl",
        "csv": tmp / "t.csv",
        "csv_gzip": tmp / "t.csv.gz",
        "orc_zstd": tmp / "t.orc",
        "parquet_snappy": tmp / "t.snappy.parquet",
        "parquet_zstd": tmp / "t.zstd.parquet",
    }
    df.to_json(files["json_lines"], orient="records", lines=True, date_format="iso")
    df.to_csv(files["csv"], index=False)
    df.to_csv(files["csv_gzip"], index=False)
    orc.write_table(table, files["orc_zstd"], compression="zstd")
    pq.write_table(table, files["parquet_snappy"], compression="snappy")
    pq.write_table(table, files["parquet_zstd"], compression="zstd")

    def reader(name: str, cols: list[str] | None):
        f = files[name]
        if name == "json_lines":  # no way to skip fields: parse all, then drop
            return lambda: pd.read_json(f, lines=True)[cols or slice(None)]
        if name.startswith("csv"):
            return lambda: pd.read_csv(f, usecols=cols, low_memory=False)
        if name.startswith("orc"):
            return lambda: pd.read_orc(f, columns=cols)
        return lambda: pd.read_parquet(f, columns=cols)

    out = {}
    for name, f in files.items():
        runs = 1 if name == "json_lines" else 3  # slow, and it cannot skip fields anyway
        back = reader(name, TWO)()
        out[name] = {
            "mb": f.stat().st_size / 1e6,
            "read_all_s": timed(reader(name, None), runs),
            "read_two_cols_s": None if name == "json_lines" else timed(reader(name, TWO), runs),
            "pickup_dtype_on_read": str(back["tpep_pickup_datetime"].dtype),
        }
    return out


def compare_partitioning(tmp: Path) -> dict:
    """One month, laid out three ways, answering the same one-day question."""
    con = duckdb.connect()
    con.sql("SET threads = 2")
    con.sql("SET partitioned_write_max_open_files = 200")
    con.sql(f"""CREATE TABLE t AS SELECT *, CAST(tpep_pickup_datetime AS DATE) AS day
                FROM '{JAN}' WHERE strftime(tpep_pickup_datetime, '%Y-%m') = '2024-01'""")
    layouts = {
        "one_file": "",
        "by_day": "PARTITION_BY (day)",
        "by_day_and_zone": "PARTITION_BY (day, PULocationID)",
    }
    out = {}
    for name, part in layouts.items():
        d = tmp / name
        if part:
            con.sql(f"COPY t TO '{d}' (FORMAT parquet, COMPRESSION zstd, {part})")
        else:
            d.mkdir()
            con.sql(f"COPY t TO '{d}/all.parquet' (FORMAT parquet, COMPRESSION zstd)")
        files = list(d.rglob("*.parquet"))
        src = f"read_parquet('{d}/**/*.parquet', hive_partitioning = true)"
        one_day = f"SELECT avg(trip_distance) FROM {src} WHERE day = DATE '2024-01-17'"
        whole = f"SELECT avg(trip_distance) FROM {src}"
        out[name] = {
            "files": len(files),
            "mb": sum(f.stat().st_size for f in files) / 1e6,
            "one_day_ms": 1000 * timed(lambda q=one_day: con.sql(q).fetchall()),
            "whole_month_ms": 1000 * timed(lambda q=whole: con.sql(q).fetchall()),
        }
    return out


ENGINE = {
    "pandas_all_columns": """
import pandas as pd
d = pd.concat([pd.read_parquet(f) for f in files])
d["hour"] = d["tpep_pickup_datetime"].dt.hour
r = d.groupby(["PULocationID", "hour"])["trip_distance"].agg(["size", "median"])
""",
    "pandas_three_columns": """
import pandas as pd
cols = ["tpep_pickup_datetime", "PULocationID", "trip_distance"]
d = pd.concat([pd.read_parquet(f, columns=cols) for f in files])
d["hour"] = d["tpep_pickup_datetime"].dt.hour
r = d.groupby(["PULocationID", "hour"])["trip_distance"].agg(["size", "median"])
""",
    "duckdb": """
import duckdb
con = duckdb.connect(config={"threads": 2})
r = con.execute('''SELECT PULocationID, hour(tpep_pickup_datetime) AS hour, count(*) AS size,
                   median(trip_distance) AS median FROM read_parquet(?) GROUP BY ALL''', [files]).df()
""",
}


def compare_engines() -> dict:
    """Each engine in its own process, so peak memory is its own."""
    files = [str(RAW / f"yellow_tripdata_{m}.parquet") for m in MONTHS[:3]]
    out = {"rows": sum(pq.read_metadata(f).num_rows for f in files)}
    for name, body in ENGINE.items():
        code = f"files = {files!r}\nimport time, resource, sys\nt = time.perf_counter()\n{body}\n"
        code += "s = time.perf_counter() - t\nm = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss\n"
        code += "print(len(r), s, m / (1e9 if sys.platform == 'darwin' else 1e6))"
        runs = []
        for _ in range(3):
            p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
            runs.append([float(x) for x in p.stdout.split()])
        mid = sorted(runs, key=lambda r: r[1])[1]
        out[name] = {"groups": int(mid[0]), "seconds_incl_import": mid[1], "peak_gb": max(x[2] for x in runs)}
    return out


if __name__ == "__main__":
    pa.set_cpu_count(2)
    tmp = Path(tempfile.mkdtemp(prefix="part03_"))
    try:
        r = {
            "formats_1m_rows": compare_formats(tmp),
            "partitioning_jan_2024": compare_partitioning(tmp),
            "engines_jan_mar_2024": compare_engines(),
        }
    finally:
        shutil.rmtree(tmp)
    save_result(3, r)
    for k, v in r.items():
        print(k, pd.DataFrame({a: b for a, b in v.items() if isinstance(b, dict)}).T, sep="\n")
