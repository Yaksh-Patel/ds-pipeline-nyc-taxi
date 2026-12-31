<h1 align="center">NYC taxi: the example behind "The Data Science Pipeline, End to End"</h1>

<p align="center">
  Predicts how long a yellow cab trip will take, from what is known when the passenger gets in.<br>
  Runnable code for a 13-part series, from raw data to monitoring.
</p>

<p align="center">
  <a href="https://yaksh-patel.github.io/blog/2026/12/28/ds-pipeline-01-the-map/"><b>Read the series</b></a> ·
  <a href="https://yaksh-patel.github.io/blog/pipeline-sheet/">One-sheet</a> ·
  <a href="https://yaksh-patel.github.io/blog/pipeline-questions/">Interview questions</a> ·
  <a href="#run-it">Run it</a>
</p>

<p align="center">
  <a href="https://github.com/Yaksh-Patel/ds-pipeline-nyc-taxi/actions/workflows/ci.yml"><img src="https://github.com/Yaksh-Patel/ds-pipeline-nyc-taxi/actions/workflows/ci.yml/badge.svg" alt="Tests on the main branch"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/licence-MIT-informational" alt="Licence: MIT"></a>
  <img src="https://img.shields.io/badge/python-3.12%2B-informational" alt="Python 3.12 or newer">
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/img/result-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/img/result-light.svg">
    <img src="docs/img/result-light.svg" width="640" alt="Bar chart of the average miss in minutes on May 2024 trips. The same guess for every trip: 9.4. The route's usual time: 5.6. Model with default settings: 4.6. Model, tuned: 4.4. Final model, tuned and trained on one more month: 4.3.">
  </picture>
</p>

**The question:** when a passenger gets into a yellow cab, how long will the trip take, and will it
run more than 10 minutes over that route's usual time?

**The result:** on 100,000 trips from May 2024, the final model's predicted trip time is off by 4.3
minutes on average. 74% of its predictions are within 5 minutes. Airport trips are harder: there it
is off by 8.6 minutes on average.

Runnable code for the 13-part series at
[yaksh-patel.github.io](https://yaksh-patel.github.io/blog/2026/12/28/ds-pipeline-01-the-map/).
Every number quoted in the posts comes from a script in `parts/` and is saved in `results/`.

> I directed this code and AI coding tools wrote most of it, as with my other public projects.

## Run it

You need Python 3.12 or newer. The tests run on 3.13.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .

# about 400 MB of public
# Parquet files
python -m taxi.download

# clean and sample
# 100,000 trips a month
python -m taxi.data

# fit the final model,
# write results/part00.json
python -m taxi.model

# any part
python parts/part05_features.py

# Part 10 scripts run as
python -m parts.part10_bundle

pytest
```

`parts/part11_managed.py` also runs the Part 10 way: `python -m parts.part11_managed`.

## What is where

| Path | What it is |
|---|---|
| `src/taxi/` | Shared code: loading, features, the final model |
| `parts/` | One or more scripts per post |
| `results/` | The numbers the posts quote |
| `service/`, `Dockerfile` | The prediction API from Part 10 |
| `tests/` | Service, data, feature and model tests from Parts 10 and 12 |
| `tools/` | The script that draws the chart above from `results/part00.json` |

**Splits:** train January–March 2024, validation April, test May. June 2024 and January 2025 are
used only for monitoring in Part 13. In the chart, the first four bars learn from January–March. The
final model learns from January–April.

**Not run here:** Docker, Terraform, Spark and the cloud deployments. Those follow the official
documentation and are labelled in the posts.

## Data

[NYC Taxi & Limousine Commission trip records](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page).
The files are not stored in this repository; `taxi.download` fetches them from the TLC's public server.

## Licence

The code is under the [MIT licence](LICENSE): use it, change it, share it, and keep the copyright
notice. The trip records belong to the NYC Taxi & Limousine Commission and aren't covered by it.

<p align="center">
  <sub>Also by me: <a href="https://yaksh-patel.github.io/ml-guide/">ML Atlas</a> ·
  <a href="https://yaksh-patel.github.io/sql-atlas/">SQL Atlas</a> ·
  <a href="https://yaksh-patel.github.io/case-atlas/">Case Atlas</a> ·
  <a href="https://yaksh-patel.github.io">yaksh-patel.github.io</a></sub>
</p>
