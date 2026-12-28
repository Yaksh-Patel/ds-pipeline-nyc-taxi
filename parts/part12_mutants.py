"""Part 12: do the tests catch anything? Break the code on purpose, one bug at a time.

Each mutant is one text replacement in a temporary copy of src/. The real files are
never touched. We record which test files fail.

python parts/part12_mutants.py               # both runs: before and after the calendar test
"""

import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from taxi.data import ROOT, save_result

FILES = ["test_data.py", "test_features.py", "test_model_quality.py"]
MUTANTS = {
    "refunds kept": ("data.py", "AND fare_amount > 0 AND total_amount > 0", ""),
    "stray dates kept": ("data.py", "strftime(tpep_pickup_datetime, '%Y-%m') = '{month}'", "true"),
    "weekday off by one": ("data.py", "isodow(tpep_pickup_datetime) - 1 AS dow", "isodow(tpep_pickup_datetime) AS dow"),
    "mean instead of median": ("features.py", 'pair_median_min=("duration_min", "median")', 'pair_median_min=("duration_min", "mean")'),
    "distance leaked in": ("features.py", 'NUM = [\n', 'NUM = [\n    "trip_distance",\n'),
    "no fallback for new routes": ("features.py", 'o["pair_median_min"].fillna(o["pu_median_min"])', 'o["pair_median_min"]'),
    "miles turned into km": ("features.py", 'return o.drop(columns="_pu_miles")', 'o["pair_median_miles"] *= 1.609\n        return o.drop(columns="_pu_miles")'),
    "is_late uses >=": ("features.py", '> d["pair_median_min"] + LATE_BY', '>= d["pair_median_min"] + LATE_BY'),
}  # fmt: skip


def run(tests: list[str], work: Path, skip: str) -> set[str]:
    """Names of the failing tests."""
    env = os.environ | {"PYTHONPATH": str(work / "src")}
    cmd = [
        sys.executable,
        "-m",
        "pytest",
        "-q",
        "-rfE",
        "--tb=no",
        "-p",
        "no:cacheprovider",
        "-k",
        f"not {skip}",
        *tests,
    ]
    out = subprocess.run(cmd, check=False, cwd=work, env=env, capture_output=True, text=True).stdout
    return set(re.findall(r"^(?:FAILED|ERROR) (.+?)(?: - .*)?$", out, flags=re.MULTILINE))


def main(skip: str) -> dict:
    found = {}
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        for folder in ("src", "tests"):
            shutil.copytree(
                ROOT / folder, work / folder, ignore=shutil.ignore_patterns("__pycache__", "*.egg-info")
            )
        shutil.copy(ROOT / "pyproject.toml", work)
        for folder in ("data", "artifacts"):  # the real trips and the shipped model, read-only use
            (work / folder).symlink_to(ROOT / folder)
        tests = [f"tests/{f}" for f in FILES]
        assert not run(tests, work, skip), "the suite must pass before we break anything"
        for name, (file, old, new) in MUTANTS.items():
            path = work / "src/taxi" / file
            good = path.read_text()
            assert good.count(old) == 1, name
            path.write_text(good.replace(old, new))
            failed = run(tests, work, skip)
            path.write_text(good)
            found[name] = {f: sorted(t.split("::")[1] for t in failed if f in t) for f in FILES}
            print(f"{name:28s}", {f: len(v) for f, v in found[name].items()} if failed else "SURVIVED")
    return found


if __name__ == "__main__":
    first = main(skip="calendar")  # my first suite did not have test_calendar_columns_...
    print()
    save_result(12, {"mutants_first_run": first, "mutants": main(skip="nothing_at_all")})
