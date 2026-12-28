# NYC taxi: the example behind "The Data Science Pipeline, End to End"

Runnable code for the 13-part series at
[yaksh-patel.github.io](https://yaksh-patel.github.io/blog/2026/12/28/ds-pipeline-01-the-map/).
Every number quoted in the posts comes from a script in `parts/` and is saved in `results/`.

**The question:** when a passenger gets into a yellow cab, how long will the trip take, and will it
run more than 10 minutes over that route's usual time?

> I directed this code and AI coding tools wrote most of it, as with my other public projects.

## Run it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
python -m taxi.download      # about 400 MB of public Parquet files
python -m taxi.data          # clean and sample 100,000 trips a month
python -m taxi.model         # fit the final model, write results/part00.json
python parts/part05_features.py   # any part; Part 10 scripts run as python -m parts.part10_bundle
pytest
```

| Path | What it is |
|---|---|
| `src/taxi/` | Shared code: loading, features, the final model |
| `parts/` | One or more scripts per post |
| `results/` | The numbers the posts quote |
| `service/`, `Dockerfile` | The prediction API from Part 10 |
| `tests/` | Service, data, feature and model tests from Parts 10 and 12 |

**Splits:** train January–March 2024, validation April, test May. June 2024 and January 2025 are
used only for monitoring in Part 13.

**Not run here:** Docker, Terraform, Spark and the cloud deployments. Those follow the official
documentation and are labelled in the posts.

## Data

[NYC Taxi & Limousine Commission trip records](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page).
The files are not stored in this repository; `taxi.download` fetches them from the TLC's public server.

## Licence

The code is under the [MIT licence](LICENSE): use it, change it, share it, and keep the copyright
notice. The trip records belong to the NYC Taxi & Limousine Commission and aren't covered by it.
