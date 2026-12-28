"""Fixtures shared by every test.

`trips` is synthetic: small, seeded, made in memory, so the suite runs on a CI
machine that has never seen the taxi files. `may` and `shipped_model` are the real
thing; tests that ask for them skip when the files are absent, unless
REQUIRE_DATA=1, which turns those skips into failures.
"""

import os

import joblib
import pandas as pd
import pytest
from synthetic import make_trips

from taxi.data import PROCESSED, TEST, load
from taxi.model import ARTIFACTS, make_pipeline


@pytest.fixture(scope="session")
def trips() -> pd.DataFrame:
    return make_trips()


@pytest.fixture(scope="session")
def small_model(trips):
    """The real pipeline, with fewer trees, fitted on synthetic trips."""
    return make_pipeline(n_estimators=60, num_leaves=15).fit(trips, trips["duration_min"])


def _need(path):
    if not path.exists():
        (pytest.fail if os.getenv("REQUIRE_DATA") else pytest.skip)(f"needs {path.name}")


@pytest.fixture(scope="session")
def may() -> pd.DataFrame:
    _need(PROCESSED / f"trips_{TEST[0]}.parquet")
    return load(TEST)


@pytest.fixture(scope="session")
def shipped_model():
    """The artefact that would be deployed, not a fresh fit."""
    _need(ARTIFACTS / "duration_model.joblib")
    return joblib.load(ARTIFACTS / "duration_model.joblib")
