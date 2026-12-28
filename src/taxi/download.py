"""Fetch the raw TLC files into data/raw (skips files already there)."""

from urllib.request import urlretrieve

from taxi.data import MONTHS, RAW

BASE = "https://d37ci6vzurychx.cloudfront.net"
FILES = {f"trip-data/yellow_tripdata_{m}.parquet": f"yellow_tripdata_{m}.parquet" for m in MONTHS}
FILES["misc/taxi_zone_lookup.csv"] = "taxi_zone_lookup.csv"
FILES["misc/taxi_zones.zip"] = "taxi_zones/taxi_zones.zip"  # zone shapes, used in Part 5

if __name__ == "__main__":
    for source, name in FILES.items():
        target = RAW / name
        if not target.exists():
            print("downloading", name)
            target.parent.mkdir(parents=True, exist_ok=True)
            part = target.with_suffix(".part")
            urlretrieve(f"{BASE}/{source}", part)
            part.rename(target)
