"""Part 2: one typed settings object. Values come from the environment, then .env, then defaults."""

from pathlib import Path

from pydantic import Field, SecretStr, ValidationError
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="TAXI_", env_file=".env", extra="ignore")

    data_dir: Path = Path("data")
    model_path: Path = Path("artifacts/duration_model.joblib")
    sample_per_month: int = Field(default=100_000, gt=0)
    log_level: str = "INFO"
    db_password: SecretStr  # no default: starting without it is an error


if __name__ == "__main__":
    import os

    try:
        Settings(_env_file=None)
    except ValidationError as e:
        print("no password  ->", e.errors()[0]["loc"], e.errors()[0]["msg"])

    os.environ["TAXI_DB_PASSWORD"] = "example-only"
    os.environ["TAXI_SAMPLE_PER_MONTH"] = "5000"
    s = Settings(_env_file=None)
    print(s)
    print("the real value, only when asked:", s.db_password.get_secret_value())

    os.environ["TAXI_SAMPLE_PER_MONTH"] = "lots"
    try:
        Settings(_env_file=None)
    except ValidationError as e:
        print("bad number   ->", e.errors()[0]["loc"], e.errors()[0]["msg"])
